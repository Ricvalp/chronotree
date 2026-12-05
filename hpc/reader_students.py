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
from hpc.train_compact import inspect_cache, inspect_hierarchy, read_json, render_script, require_hash  # noqa: E402
from stmem.config import digest, run_dir, validate_config  # noqa: E402
from stmem.data.hierarchy_cache import default_hierarchy_root  # noqa: E402
from stmem.vision.frozen import resolve_visual_features  # noqa: E402

ARMS = ("tree_random", "flat_random", "tree_effect", "tree_scratch")


def student_config(base, arm, root, hierarchy, args):
    cfg = deepcopy(base)
    scratch = arm == "tree_scratch"
    family = "flat" if arm == "flat_random" else "tree"
    cfg.update(stage="compact", profile="b200_2gpu")
    cfg["paths"]["run_root"] = str(root)
    cfg["checkpoints"]["compact"] = str(run_dir(cfg, "compact") / "selected.pt")
    model, training = cfg["model"], cfg["training"]
    if resolve_visual_features(cfg)["mode"] != "clip_rn50_layer1":
        raise ValueError("This campaign requires the full-history teacher's frozen CLIP RN50 layer1 recipe")
    model.update(budget=128, budgets=[128])
    teacher_batch = training["effective_batch"]
    effective = teacher_batch * (2 if scratch else 1)
    if effective % 2:
        raise ValueError(f"Effective batch {effective} must divide across two training GPUs")
    if scratch:
        cfg["checkpoints"].pop("teacher", None)
        model["checkpoint_blocks"] = True
        training.pop("hierarchy_cache_root", None)
    else:
        training["hierarchy_cache_root"] = str(hierarchy)
    training.update(
        student_initialization="scratch" if scratch else "teacher",
        context_mix={family: 1.0}, intermediate_probability=0.0,
        tree_refinement_candidates=args.candidates if arm == "tree_effect" else 1,
        steps=args.steps, schedule_steps=args.steps, lr=1e-4, warmup_steps=1000,
        effective_batch=effective, microbatch=min(effective // 2, args.scratch_microbatch if scratch else 64),
        workers=4 if scratch else 16, prefetch_factor=1 if scratch else 2,
        checkpoint_every=10000, checkpoint_steps=list(range(10000, args.steps + 1, 10000)),
        save_best_loss=True, log_every=1, attention_every=0,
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
    if source_hash(Path(plan["repo"])) != plan["source_sha256"]:
        raise ValueError("Training source changed after submission")
    if plan["resume"]:
        require_hash(plan["resume"], plan["resume_sha256"], "Resume checkpoint")
    elif (Path(plan["output"]) / "last.pt").exists():
        raise ValueError("A checkpoint appeared after submission; use --resume")
    # TrainingData verifies the revision-level alignment. The frozen path also
    # verifies cache and hierarchy identities against its actual data and policy.
    if plan["teacher"]:
        require_hash(plan["teacher"], plan["teacher_sha256"], "Selected teacher")


def launch(repo, site, args, arm, cfg, teacher, fingerprint):
    name = cfg["tracking"]["name"]
    generated = repo / "hpc/generated" / name
    generated.mkdir(parents=True, exist_ok=True)
    with (generated / "launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        output = run_dir(cfg, "compact")
        cfg_path = generated / "config.yaml"
        receipt = generated / "submitted.json"
        previous = read_json(receipt) if receipt.exists() else None
        signature = digest([cfg, fingerprint, teacher.get("checkpoint_sha256")])
        if cfg_path.exists() and yaml.safe_load(cfg_path.read_text()) != cfg:
            raise ValueError(f"{name} already contains a different experiment; choose a fresh --name")
        if previous and previous["signature"] != signature:
            raise ValueError(f"Source or teacher changed since submitting {name}; use a fresh --name")
        if (output / "complete.json").exists():
            print(f"{arm}: complete at {output}")
            return
        if previous and args.submit and previous["job_id"] in active_user_job_ids():
            print(f"{arm}: already submitted as {previous['job_id']}")
            return
        if (previous or (output / "last.pt").exists()) and not args.resume:
            raise ValueError(f"{name} has a previous attempt; use --resume")
        if not cfg_path.exists():
            if output.exists() and any(output.iterdir()):
                raise ValueError(f"Unowned nonempty training directory {output}")
            cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        checkpoint = output / "last.pt"
        resume = str(checkpoint) if args.resume and checkpoint.exists() else None
        logs = generated / "logs"
        logs.mkdir(exist_ok=True)
        plan = dict(name=name, repo=str(repo), python=site.get("STMEM_PYTHON") or str(repo / ".venv/bin/python"),
                    config=str(cfg_path), config_sha256=sha256(cfg_path), source_sha256=fingerprint,
                    teacher=teacher.get("checkpoint"), teacher_sha256=teacher.get("checkpoint_sha256"),
                    output=str(output), logs=str(logs), script=str(generated / "train.sbatch"),
                    partition="aiq", gres="gpu:b200:2", gpus=2, cpus=64, mem="192G",
                    walltime=args.walltime, resume=resume, resume_sha256=sha256(checkpoint) if resume else None,
                    attention_every=0)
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
    parser.add_argument("--site", type=Path, default=REPO / "hpc/site_b200_4gpu.env")
    parser.add_argument("--name", type=profile_name, default="reader_students_140k")
    parser.add_argument("--cache-name", type=profile_name, default="memory_fv140k_seed0")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--steps", type=positive_integer, default=200_000)
    parser.add_argument("--candidates", type=int, choices=range(4, 9), default=4)
    parser.add_argument("--scratch-microbatch", type=positive_integer, default=4)
    parser.add_argument("--eval-every", type=positive_integer, default=2000)
    parser.add_argument("--eval-episodes", type=positive_integer, default=200)
    parser.add_argument("--eval-workers", type=positive_integer, default=4)
    parser.add_argument("--walltime", type=walltime, default="72:00:00")
    args = parser.parse_args(argv)
    try:
        site = read_site(args.site)
        repo = absolute_path(site.get("STMEM_REPO_ROOT", REPO), REPO)
        fingerprint = source_hash(repo)
        teacher, hierarchy = {}, None
        # The frozen configuration comes directly from the accepted checkpoint.
        # For a scratch-only job, the same published recipe suffices on its own.
        cache_plan = repo / "hpc/generated" / args.cache_name / "plan.json"
        if set(args.arms) != {"tree_scratch"}:
            base, teacher, manifest = inspect_cache(cache_plan)
            leaves = Path(base["paths"]["cache_root"]) / digest(manifest["identity"])[:24]
            hierarchy = default_hierarchy_root(leaves, manifest)
            inspect_hierarchy(leaves, hierarchy)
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
            root = repo / "runs" / f"{args.name}_{arm}"
            cfg = student_config(base, arm, root, hierarchy, args)
            launch(repo, site, args, arm, cfg, {} if arm == "tree_scratch" else teacher, fingerprint)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
