#!/usr/bin/env python3
"""Render or submit independent single-reader students with asynchronous validation."""
from __future__ import annotations

import argparse
from copy import deepcopy
import fcntl
from pathlib import Path
import subprocess
import sys

import yaml

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from hpc.plan import active_user_job_ids, positive_integer, read_site, resolved_config, save_json, sha256, source_hash  # noqa: E402
from hpc.profile_memory import absolute_path, profile_name, walltime  # noqa: E402
from hpc.train_compact import inspect_cache, inspect_hierarchy, inspect_selected_teacher, read_json, render_script, require_hash  # noqa: E402
from hpc.utility_jobs import validate_resources  # noqa: E402
from stmem.config import digest, run_dir, validate_config  # noqa: E402
from stmem.data.hierarchy_cache import default_hierarchy_root  # noqa: E402
from stmem.vision.frozen import resolve_visual_features  # noqa: E402

DEFAULT_ARMS = ("tree_random", "flat_random", "tree_effect", "tree_scratch")
SCRATCH_BUDGETS = {"tree_scratch": 128, "tree_scratch_b512": 512}
# Job identifiers are also the run directory and the W&B display name.
# Each tuple specifies the sole history reader, its token limit and initialization.
ORIGINAL_A2A_ARMS = {
    "a2a_01": ("tree", 512, "teacher"),
    "a2a_02": ("flat", 512, "teacher"),
    "a2a_03": ("tree", 512, "teacher_trainable_tokenizer"),
    "a2a_04": ("flat", 512, "teacher_trainable_tokenizer"),
    "a2a_05": ("tree", 128, "teacher_trainable_tokenizer"),
    "a2a_06": ("flat", 128, "teacher_trainable_tokenizer"),
}
A2A_ARMS = {
    **ORIGINAL_A2A_ARMS,
    "a2a_07": ("tree", 128, "teacher"),
    "a2a_08": ("flat", 128, "teacher"),
    "a2a_09": ("tree", 512, "teacher"),
    "a2a_10": ("flat", 512, "teacher"),
}
ARMS = (*DEFAULT_ARMS, "tree_scratch_b512", *A2A_ARMS)
# Source recorded by the original four 200k runs (53ba4a2).
_RANDOM_ONLY_SOURCE = "f93005cbe9f020f0a853a96e4f628bd31c61335cd7d8e9524f61f12cdc897bd3"
# Reviewed a2a source transitions preserve the original training configuration.
_A2A_ORIGINAL_SOURCE = "a71bc62b79bda997e9b647518e266db500ac771e5e69c45ade7f879d8ea7cf4b"
_A2A_DIAGNOSTICS_SOURCE = "711c480c56f5adea5e2eee4631b18bf56f35a76769d1d0b91b3a26892c9d3cfb"
_A2A_FIXED_SOURCE = "a0507df3fcb9830547e7b6fde15e2f6b6e13ad32c2847e92868f721fe03782f1"
_RANDOM_MONITOR_SOURCE = "e72ba6ea0e39f82c6c1c3fb5390d62dc4a2a6af90abe7842db297555db6ab24c"
_PACKED_READER_SOURCE = "daae4dbc66a64eeb61f5b47bfb93222b11746a4355f4131b20ad0eaee739ca9a"


def arm_recipe(arm):
    if arm in A2A_ARMS:
        return A2A_ARMS[arm]
    return (
        "flat" if arm == "flat_random" else "tree",
        SCRATCH_BUDGETS.get(arm, 128), "scratch" if arm in SCRATCH_BUDGETS else "teacher",
    )


def student_config(base, arm, root, hierarchy, args):
    cfg = deepcopy(base)
    family, budget, initialization = arm_recipe(arm)
    scratch = initialization == "scratch"
    live = initialization != "teacher"
    cfg.update(stage="compact", profile="h200_2gpu" if arm in {"a2a_05", "a2a_06"} else "b200_2gpu")
    cfg["paths"]["run_root"] = str(root)
    cfg["checkpoints"]["compact"] = str(run_dir(cfg, "compact") / "selected.pt")
    model, training = cfg["model"], cfg["training"]
    if resolve_visual_features(cfg)["mode"] != "clip_rn50_layer1":
        raise ValueError("This campaign requires the full-history teacher's frozen CLIP RN50 layer1 recipe")
    model.update(budget=budget, budgets=[budget])
    teacher_batch = training["effective_batch"]
    effective = teacher_batch * (2 if scratch else 1)
    if effective % 2:
        raise ValueError(f"Effective batch {effective} must divide across two training GPUs")
    if scratch:
        cfg["checkpoints"].pop("teacher", None)
        model["checkpoint_blocks"] = True
    if live:
        training.pop("hierarchy_cache_root", None)
    else:
        training["hierarchy_cache_root"] = str(hierarchy)
    training.update(
        student_initialization=initialization,
        context_mix={family: 1.0}, intermediate_probability=0.0,
        tree_refinement_candidates=args.candidates if arm == "tree_effect" else 1,
        steps=args.steps, schedule_steps=args.steps, lr=1e-4, warmup_steps=1000,
        effective_batch=effective, microbatch=min(effective // 2, args.scratch_microbatch if live else 64),
        workers=4 if live else 16, prefetch_factor=1 if live else 2,
        checkpoint_every=10000, checkpoint_steps=list(range(10000, args.steps + 1, 10000)),
        save_best_loss=True, log_every=1, attention_every=10,
        periodic_rollouts={"enabled": True, "every_steps": args.eval_every,
                           "episodes": args.eval_episodes, "workers": args.eval_workers,
                           "gpu_index": 0, "execute_actions": 8},
    )
    cfg["tracking"].update(enabled=True, mode="online", system_stats=True, name=root.name,
                           scenes={"enabled": False})
    validate_config(cfg)
    return cfg


def ready_plan(path):
    plan = read_json(path)
    require_hash(plan["config"], plan["config_sha256"], "Reader student configuration")
    if source_hash(Path(plan.get("code_root", plan["repo"]))) != plan["source_sha256"]:
        raise ValueError("Training source changed after submission")
    if plan["resume"]:
        require_hash(plan["resume"], plan["resume_sha256"], "Resume checkpoint")
    elif (Path(plan["output"]) / "last.pt").exists():
        raise ValueError("A checkpoint appeared after submission; use --resume")
    # TrainingData verifies the revision-level alignment. The frozen path also
    # verifies cache and hierarchy identities against its actual data and policy.
    if plan["teacher"]:
        require_hash(plan["teacher"], plan["teacher_sha256"], "Selected teacher")
    if plan.get("packed_arrays_root"):
        require_hash(Path(plan["packed_arrays_root"]) / "manifest.json", plan["packed_arrays_manifest_sha256"],
                     "Packed-array manifest")


def launch(repo, code_root, site, args, arm, cfg, teacher, fingerprint):
    name = cfg["tracking"]["name"]
    generated = repo / "hpc/generated" / name
    generated.mkdir(parents=True, exist_ok=True)
    with (generated / "launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        output = run_dir(cfg, "compact")
        cfg_path = generated / "config.yaml"
        receipt = generated / "submitted.json"
        previous = read_json(receipt) if receipt.exists() else None
        # Resume validation hashes the saved training config. Hold its original
        # bytes, even though the trainer now always uses random-only monitoring.
        if args.resume and cfg_path.exists():
            saved_cfg = yaml.safe_load(cfg_path.read_text())
            comparable = deepcopy(saved_cfg)
            comparable["training"]["periodic_rollouts"].pop("router_evaluation", None)
            if args.upgrade_monitoring and comparable["training"]["attention_every"] == 0:
                comparable["training"]["attention_every"] = cfg["training"]["attention_every"]
            if comparable == cfg:
                cfg = saved_cfg
        teacher_sha = teacher.get("checkpoint_sha256")
        signature = digest([cfg, fingerprint, teacher_sha])
        if cfg_path.exists() and yaml.safe_load(cfg_path.read_text()) != cfg:
            raise ValueError(f"{name} already contains a different experiment; choose a fresh --name")
        if (output / "complete.json").exists():
            print(f"{arm}: complete at {output}")
            return
        if previous and (args.submit or args.upgrade_monitoring) and previous["job_id"] in active_user_job_ids():
            print(f"{arm}: already submitted as {previous['job_id']}")
            return
        previous_source = None
        if previous and previous["signature"] != signature:
            reviewed_sources = ()
            if arm in A2A_ARMS and args.resume and fingerprint in (_RANDOM_MONITOR_SOURCE, _PACKED_READER_SOURCE):
                reviewed_sources = (_A2A_ORIGINAL_SOURCE, _A2A_DIAGNOSTICS_SOURCE, _A2A_FIXED_SOURCE, _RANDOM_MONITOR_SOURCE)
            elif arm not in A2A_ARMS and args.upgrade_monitoring:
                reviewed_sources = (_RANDOM_ONLY_SOURCE,)
            previous_source = next((source for source in reviewed_sources
                                    if previous["signature"] == digest([cfg, source, teacher_sha])), None)
            if previous_source is None:
                raise ValueError(f"Source or teacher changed since submitting {name}; "
                                 "no matching reviewed resume migration")
        if (previous or (output / "last.pt").exists()) and not args.resume:
            raise ValueError(f"{name} has a previous attempt; use --resume")
        if not cfg_path.exists():
            if output.exists() and any(output.iterdir()):
                raise ValueError(f"Unowned nonempty training directory {output}")
            cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        checkpoint = output / "last.pt"
        if not checkpoint.is_file():
            if args.upgrade_monitoring and previous:
                raise ValueError(f"Cannot resume {name}: missing checkpoint {checkpoint}")
            if previous and args.resume:
                metrics = output / "metrics.jsonl"
                if (any(output.glob("*.pt")) or (output / "partial.json").exists()
                        or (metrics.exists() and metrics.stat().st_size)):
                    raise ValueError(f"Cannot resume {name}: training artifacts exist but {checkpoint} is missing")
                print(f"{arm}: previous attempt saved no updates; starting at step zero")
        resume = str(checkpoint) if args.resume and checkpoint.exists() else None
        logs = generated / "logs"
        logs.mkdir(exist_ok=True)
        h200 = cfg["profile"] == "h200_2gpu"
        plan = dict(name=name, repo=str(repo), python=site.get("STMEM_PYTHON") or str(repo / ".venv/bin/python"),
                    config=str(cfg_path), config_sha256=sha256(cfg_path), source_sha256=fingerprint,
                    teacher=teacher.get("checkpoint"), teacher_sha256=teacher.get("checkpoint_sha256"),
                    output=str(output), logs=str(logs), script=str(generated / "train.sbatch"),
                    partition="gpuq" if h200 else "aiq", gres="gpu:h200:2" if h200 else "gpu:b200:2",
                    gpus=2, cpus=64, mem="192G",
                    walltime=args.walltime or ("36:00:00" if arm in A2A_ARMS else "72:00:00"),
                    resume=resume, resume_sha256=sha256(checkpoint) if resume else None,
                    attention_every=10,
                    scratch_no_recompute=arm in SCRATCH_BUDGETS and args.scratch_no_recompute)
        if arm in A2A_ARMS:
            plan["job_name"] = arm
        if args.stage_features is not None:
            plan["stage_features"] = str(args.stage_features)
        if args.packed_root is not None:
            plan["packed_arrays_root"] = str(args.packed_root)
            plan["packed_arrays_manifest_sha256"] = sha256(args.packed_root / "manifest.json")
        if args.workers_per_rank is not None:
            plan["loader_workers"] = args.workers_per_rank
        if code_root != repo:
            plan["code_root"] = str(code_root)
        if previous_source:
            plan["previous_source_sha256"] = previous_source
        if args.exclude:
            validate_resources(plan["partition"], "h200" if h200 else "b200", args.exclude)
            plan["exclude"] = args.exclude
        plan["startup_plan"] = str(generated / "attempts" / (digest(plan)[:24] + ".json"))
        save_json(Path(plan["startup_plan"]), plan)
        save_json(generated / "plan.json", plan)
        Path(plan["script"]).write_text(render_script(plan, site, cfg, startup_module="hpc.reader_students"))
        if args.submit:
            raw = subprocess.check_output(["sbatch", "--parsable", plan["script"]], text=True)
            job_id = raw.strip().split(";")[0]
            if not job_id.isdecimal():
                raise ValueError(f"Unexpected sbatch receipt: {raw!r}")
            save_json(receipt, {"job_id": job_id, "signature": signature, "previous_job_id":
                                previous["job_id"] if previous else None})
            print(f"{arm}: submitted {job_id}, training output {output}", flush=True)
        else:
            print(f"{arm}: dry run, {plan['script']}, effective batch {cfg['training']['effective_batch']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Render scripts without submitting (default)")
    mode.add_argument("--submit", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume last.pt; skip complete or active arms")
    parser.add_argument("--upgrade-monitoring", action="store_true",
                        help="On resume from the original specialist release, enable attention metrics")
    parser.add_argument("--site", type=Path, default=REPO / "hpc/site_b200_4gpu.env")
    parser.add_argument("--h200-site", type=Path, default=REPO / "hpc/site_h200_2gpu.env",
                        help="Site account, QOS and environment for H200 allocations")
    parser.add_argument("--name", type=profile_name, default="reader_students_140k")
    parser.add_argument("--cache-name", type=profile_name, default="memory_fv140k_seed0")
    parser.add_argument("--code-root", type=Path,
                        help="Checkout to execute; caches, run directories and launch receipts stay under the site repo")
    arms = parser.add_mutually_exclusive_group()
    arms.add_argument("--arms", nargs="+", choices=ARMS, default=DEFAULT_ARMS)
    arms.add_argument("--a2a", action="store_true", help="Select the original six teacher-initialized experiments (a2a_01–06)")
    parser.add_argument("--steps", type=positive_integer, default=200_000)
    parser.add_argument("--candidates", type=int, choices=range(4, 9), default=4)
    parser.add_argument("--scratch-microbatch", type=positive_integer, default=4)
    parser.add_argument("--stage-features", type=Path, metavar="NODE_LOCAL_DIR",
                        help="Stage verified CLIP descriptors on node-local disk for trainable-tokenizer arms")
    parser.add_argument("--packed-root", type=Path,
                        help="Use verified shared arrays for frozen student history reads")
    parser.add_argument("--workers-per-rank", type=positive_integer,
                        help="Runtime loader workers per frozen training rank (default from the saved configuration)")
    parser.add_argument("--scratch-no-recompute", action="store_true",
                        help="Keep encoder activations on GPU for scratch training; runtime-only, uses more GPU memory")
    parser.add_argument("--eval-every", type=positive_integer, default=2000)
    parser.add_argument("--eval-episodes", type=positive_integer, default=200)
    parser.add_argument("--eval-workers", type=positive_integer, default=4)
    parser.add_argument("--walltime", type=walltime, help="Defaults to 36h for a2a jobs and 72h for the original jobs")
    parser.add_argument("--exclude", help="Comma-separated Slurm node names to avoid for this allocation")
    args = parser.parse_args(argv)
    if args.a2a:
        args.arms = tuple(ORIGINAL_A2A_ARMS)
    if args.upgrade_monitoring and not args.resume:
        parser.error("--upgrade-monitoring requires --resume")
    try:
        site = read_site(args.site)
        repo = absolute_path(site.get("STMEM_REPO_ROOT", REPO), REPO)
        code_root = absolute_path(args.code_root, repo) if args.code_root is not None else repo
        if args.code_root is not None:
            for relative in ("src/stmem/train.py", "hpc/reader_students.py", "hpc/run_job.sh"):
                if not (code_root / relative).is_file():
                    raise ValueError(f"Incomplete --code-root checkout: missing {code_root / relative}")
        fingerprint = source_hash(code_root)
        teacher, hierarchy = {}, None
        # The frozen configuration comes directly from the accepted checkpoint.
        # For a scratch-only job, the same published recipe suffices on its own.
        cache_plan = repo / "hpc/generated" / args.cache_name / "plan.json"
        initializations = {arm_recipe(arm)[2] for arm in args.arms}
        if args.stage_features is not None:
            if "teacher" in initializations:
                parser.error("--stage-features requires trainable-tokenizer arms")
            if not args.stage_features.is_absolute():
                parser.error("--stage-features requires an absolute node-local directory")
        if (args.packed_root is not None or args.workers_per_rank is not None) and initializations != {"teacher"}:
            parser.error("--packed-root and --workers-per-rank require frozen-tokenizer arms")
        if "teacher" in initializations:
            base, teacher, manifest = inspect_cache(cache_plan)
            leaves = Path(base["paths"]["cache_root"]) / digest(manifest["identity"])[:24]
            hierarchy = default_hierarchy_root(leaves, manifest)
            inspect_hierarchy(leaves, hierarchy)
            if args.packed_root is not None:
                from stmem.data.packed_arrays import validate_packed_arrays

                args.packed_root = absolute_path(args.packed_root, repo)
                validate_packed_arrays(leaves, hierarchy, args.packed_root)
        elif "teacher_trainable_tokenizer" in initializations:
            base, teacher = inspect_selected_teacher(cache_plan)
        elif cache_plan.exists():
            # Match a scratch-only submit/resume to the all-arm command. Only the
            # recipe is needed here; no teacher weights or learned cache are read.
            recipe = read_json(cache_plan)
            require_hash(recipe["config"], recipe["config_sha256"], "Reference configuration")
            base = yaml.safe_load(Path(recipe["config"]).read_text())
        else:
            base = resolved_config(repo / "configs/teacher_fv_no_prop_10hz.yaml")
            for key in ("data_root", "cache_root"):
                base["paths"][key] = str(absolute_path(site.get("STMEM_" + key.upper()) or base["paths"][key], repo))
        for arm in dict.fromkeys(args.arms):
            root = repo / "runs" / (arm if arm in A2A_ARMS else f"{args.name}_{arm}")
            cfg = student_config(base, arm, root, hierarchy, args)
            job_site = read_site(args.h200_site) if cfg["profile"] == "h200_2gpu" else site
            launch(repo, code_root, job_site, args, arm, cfg, {} if arm in SCRATCH_BUDGETS else teacher, fingerprint)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
