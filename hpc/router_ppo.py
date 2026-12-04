#!/usr/bin/env python3
"""Prepare one bounded, train-scene router-only PPO pilot on a frozen student.

One Slurm task runs a coordinator and independent GPU-bound rollout workers;
this is not DDP and does not update the student. Default operation is dry-run.
Only --submit contacts Slurm. Scientific options and source are immutable after
rendering; --resume preserves the same planned rollout episodes and checkpoints.
"""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from hpc.plan import (  # noqa: E402
    WANDB_SITE_VARIABLES, active_user_job_ids, config_hashes,
    positive_integer, read_site, resolved_config, sha256,
)
from hpc.profile_memory import absolute_path, profile_name, walltime  # noqa: E402
from hpc.utility_jobs import (  # noqa: E402
    current_source_snapshot, immutable_json, read_json, source_inputs,
    submit_job, validate_resources,
)
from hpc.utility_source import verify_study_source  # noqa: E402

SCHEMA = "router_ppo_hpc_v1"


def scientific_options(args):
    return {
        "updates": args.updates, "episodes_per_update": args.episodes_per_update,
        "seed": args.seed, "reader": args.reader,
        "actor_workers": args.gpus * args.workers_per_gpu,
        "num_gpus": args.gpus, "workers_per_gpu": args.workers_per_gpu,
        "threads_per_worker": args.threads_per_worker,
    }


def launch_options(args):
    return {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
            if key not in {"name", "site", "stage", "dry_run", "submit", "resume"}}


def render_script(plan, site):
    """Literal resources, frozen source checks, and an allocation-specific stop."""
    resources = plan["resources"]
    root = Path(plan["code_root"])
    logs = Path(plan["logs"])
    directives = {
        "job-name": "stmem_router_ppo", "nodes": "1", "ntasks": "1",
        "partition": resources["partition"], "gres": f"gpu:{resources['gpu_type']}:{resources['gpus']}",
        "cpus-per-task": str(resources["cpus"]), "mem": resources["mem"], "time": resources["walltime"],
        "signal": "B:USR1@180", "output": str(logs / "router_ppo_%j.out"),
        "error": str(logs / "router_ppo_%j.err"),
    }
    if resources["exclude"]:
        directives["exclude"] = resources["exclude"]
    for key in ("ACCOUNT", "QOS", "CONSTRAINT"):
        if site.get("STMEM_" + key):
            directives[key.lower()] = site["STMEM_" + key]
    if any("\n" in value or "\r" in value for value in directives.values()):
        raise ValueError("Newline in Slurm directive")
    lines = ["#!/usr/bin/env bash", *(f"#SBATCH --{key}={shlex.quote(value)}" for key, value in directives.items()),
             "set -euo pipefail", f"cd {shlex.quote(str(root))}"]
    if site.get("STMEM_ACTIVATE"):
        lines.append(f"source {shlex.quote(site['STMEM_ACTIVATE'])}")
    exports = {
        "PYTHONPATH": str(root / "src"), "GIT_CEILING_DIRECTORIES": str(root.parent),
        "STMEM_SITE_FILE": "/dev/null", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1", "PYTHONFAULTHANDLER": "1",
        **{key: site[key] for key in WANDB_SITE_VARIABLES if key in site},
        "WANDB_PROJECT": "chronotree-routers",
    }
    for key, value in sorted(exports.items()):
        lines.append(f"export {key}={shlex.quote(str(value))}" if value else f"unset {key}")
    lines.append("unset STMEM_DATA_ROOT STMEM_CACHE_ROOT STMEM_RUN_ROOT RANK LOCAL_RANK WORLD_SIZE WANDB_RUN_ID WANDB_RESUME")
    guard = (
        "import json; from pathlib import Path; from hpc.plan import sha256,source_hash; "
        f"p=json.load(open({plan['job_plan']!r})); "
        "assert source_hash(Path(p['code_root']))==p['source_sha256'],'PPO source changed'; "
        "assert all(sha256(Path(k))==v for k,v in p['inputs'].items()),'Frozen PPO inputs changed'"
    )
    lines.append(shlex.join([plan["python"], "-c", guard]))
    lines.append(f"export STMEM_STOP_FILE={shlex.quote(str(Path(plan['script']).parent / 'stops'))}"
                 '/"${SLURM_JOB_ID:-local_$$}.stop"')
    command = ["srun", "--ntasks=1", f"--cpus-per-task={resources['cpus']}",
               "--cpu-bind=cores", "--gpu-bind=none", *plan["command"]]
    lines.append("exec " + shlex.quote(str(root / "hpc/run_job.sh")) + ' "$STMEM_STOP_FILE" '
                 + shlex.join(command) + ' --stop-file "$STMEM_STOP_FILE"')
    return "\n".join(lines) + "\n"


def render_plan(args, repo, site, generated):
    from stmem.training.router_ppo_manifest import prepare_manifest

    source_repo = absolute_path(args.source_repo or repo, repo)
    code_root = current_source_snapshot(source_repo, generated)
    receipt = read_json(code_root / ".utility-source.json")
    source = {"git": receipt["git"], "source_sha256": receipt["source_sha256"], "dirty": False}
    checkpoint = absolute_path(args.checkpoint, repo)
    router_checkpoint = absolute_path(args.router_checkpoint, repo)
    study = absolute_path(args.study_manifest, repo)
    config = absolute_path(args.config, repo)
    cfg = resolved_config(config)
    for variable, key in (("STMEM_DATA_ROOT", "data_root"), ("STMEM_CACHE_ROOT", "cache_root")):
        cfg["paths"][key] = str(absolute_path(site.get(variable) or cfg["paths"][key], repo))
    output = repo / "runs" / args.name
    cfg["paths"]["run_root"] = str(output)
    cfg.setdefault("tracking", {}).update(enabled=True, project="chronotree-routers")
    if (site.get("WANDB_MODE") or cfg["tracking"].get("mode")) == "disabled":
        raise ValueError("PPO requires W&B tracking (online or offline)")
    options = scientific_options(args)
    manifest = prepare_manifest(checkpoint, router_checkpoint, study, cfg, output,
                                options=options, source=source)
    options = manifest["options"]
    manifest_path = output / "manifest.json"
    immutable_json(manifest_path, manifest)
    # Pin original launch inputs as well as immutable runtime snapshots. These
    # are small manifests/checkpoints, never the large encoded/label caches.
    inputs = {**source_inputs(code_root), **config_hashes(config)}
    for path in (checkpoint, router_checkpoint, study, manifest_path,
                 output / "frozen/student.pt", output / "frozen/initial_router.pt",
                 output / "frozen/policy_config.json"):
        inputs[str(path)] = sha256(path)
    for dependency in manifest.get("dependencies", {}).values():
        path, expected = Path(dependency["path"]), dependency["sha256"]
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"PPO dependency changed during rendering: {path}")
        inputs[str(path)] = expected
    python = site.get("STMEM_PYTHON") or str(repo / ".venv/bin/python")
    logs = generated / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    script, job_path = generated / "train_ppo.sbatch", generated / "train_ppo.json"
    plan = {
        "schema": SCHEMA, "name": args.name, "key": "train_router_ppo", "repo": str(repo),
        "source_repo": str(source_repo), "code_root": str(code_root), "source_sha256": source["source_sha256"],
        "python": python, "manifest": str(manifest_path), "manifest_sha256": sha256(manifest_path),
        "experiment_id": manifest["experiment_id"], "output": str(output), "inputs": inputs,
        "script": str(script), "job_plan": str(job_path), "logs": str(logs),
        "resources": {"partition": args.partition, "gpu_type": args.gpu_type, "gpus": args.gpus,
                      "cpus": args.cpus, "mem": args.mem, "walltime": args.walltime, "exclude": args.exclude,
                      "nodes": 1, "slurm_tasks": 1, "actor_workers": options["actor_workers"]},
        "options": options,
        "command": [python, "-u", "-m", "stmem.training.router_ppo", "--manifest", str(manifest_path),
                    "--output", str(output), "--resume"],
        "launch_options": launch_options(args), "job_count": 1,
        "planned_training_episodes": args.updates * args.episodes_per_update,
        "estimated_gpu_hours": "unknown; measure this bounded pilot",
        "scope": "Router-only PPO on the training pool; frozen student; no validation/test reward or tuning",
    }
    immutable_json(job_path, plan)
    rendered = render_script(plan, site)
    if script.exists() and script.read_text() != rendered:
        raise ValueError("PPO batch script changed; choose a fresh --name")
    script.write_text(rendered)
    subprocess.run(["bash", "-n", str(script)], check=True)
    return plan


def validate_plan(plan):
    if plan.get("schema") != SCHEMA:
        raise ValueError("Not a router PPO launch plan")
    manifest_path = Path(plan["manifest"])
    if not manifest_path.is_file() or sha256(manifest_path) != plan["manifest_sha256"]:
        raise ValueError("Frozen PPO manifest changed")
    verify_study_source(plan["code_root"], manifest_path)
    if any(not Path(path).is_file() or sha256(Path(path)) != expected for path, expected in plan["inputs"].items()):
        raise ValueError("Frozen PPO inputs changed")
    if read_json(plan["job_plan"]) != plan:
        raise ValueError("PPO job receipt differs from the launch plan")


def status(plan):
    """Read small progress records only; do not load policies or query Slurm."""
    output = Path(plan["output"])
    path = output / "complete.json"
    if not path.is_file():
        path = output / "partial.json"
    receipt = read_json(path) if path.is_file() else None
    if receipt and receipt.get("experiment_id") != plan["experiment_id"]:
        raise ValueError("PPO completion belongs to another experiment")
    receipt_steps = receipt.get("updates_completed", 0) if receipt else 0
    metric_paths = sorted((output / "metrics").glob("update_[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9].json"))
    metric_steps = read_json(metric_paths[-1])["ppo/update"] if metric_paths else 0
    planned = plan["options"]["updates"]
    for step in (receipt_steps, metric_steps):
        if isinstance(step, bool) or not isinstance(step, int) or not 0 <= step <= planned:
            raise ValueError("PPO progress is outside the planned update budget")
    if metric_paths and metric_steps != int(metric_paths[-1].stem.removeprefix("update_")):
        raise ValueError("PPO metric filename and update disagree")
    stale = bool(receipt and receipt.get("status") != "complete" and metric_steps > receipt_steps)
    progress_path = output / "progress.json"
    progress = read_json(progress_path) if progress_path.is_file() else None
    return {
        "status": "incomplete" if stale else receipt.get("status", "unknown") if receipt else "not_completed",
        "updates_completed": max(receipt_steps, metric_steps),
        "planned_updates": planned, "planned_training_episodes": plan["planned_training_episodes"],
        "partial_receipt_stale": stale,
        "last_collection_progress": ({key: progress.get(key) for key in ("update", "completed", "planned", "seconds")}
                                     if progress else None),
        "output": str(output), "logs": plan["logs"],
        "note": "Last recorded filesystem progress, not live Slurm status; model/input hashes are checked before submission or reuse",
    }


def completed(plan):
    path = Path(plan["output"]) / "complete.json"
    if not path.is_file():
        return False
    receipt = read_json(path)
    expected = plan["options"]["updates"]
    if (receipt.get("status") != "complete" or receipt.get("experiment_id") != plan["experiment_id"]
            or receipt.get("updates_completed") != expected or receipt.get("planned_updates") != expected
            or receipt.get("checkpoint") != "last.pt"):
        raise ValueError("PPO completion receipt differs from its fixed training budget")
    checkpoint = Path(plan["output"]) / "last.pt"
    if not checkpoint.is_file() or sha256(checkpoint) != receipt.get("checkpoint_sha256"):
        raise ValueError("Completed PPO checkpoint changed")
    return True


def main(argv=None):
    supplied = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--submit", action="store_true")
    parser.add_argument("--site", type=Path, default=REPO / "hpc/site_b200_4gpu.env")
    parser.add_argument("--source-repo", type=Path)
    parser.add_argument("--name", type=profile_name, default="utility_router_std95k_tree_ppo")
    parser.add_argument("--stage", choices=("train", "status"), default="train")
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/utility_router_std95k/frozen/student.pt"))
    parser.add_argument("--router-checkpoint", type=Path,
                        default=Path("runs/utility_router_std95k_preferences_16k_20k/fits/tree_regression/step_00020000.pt"))
    parser.add_argument("--study-manifest", type=Path, default=Path("runs/utility_router_std95k/manifest.json"))
    parser.add_argument("--config", type=Path, default=Path("runs/utility_router_std95k/screening/policy_config.json"))
    parser.add_argument("--reader", choices=("TREE", "FLAT"), default="TREE")
    parser.add_argument("--updates", type=positive_integer, default=16)
    parser.add_argument("--episodes-per-update", type=positive_integer, default=32)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--gpus", type=positive_integer, default=4)
    parser.add_argument("--workers-per-gpu", type=positive_integer, default=2)
    parser.add_argument("--threads-per-worker", type=positive_integer, default=2)
    parser.add_argument("--partition", default="aiq")
    parser.add_argument("--gpu-type", default="b200")
    parser.add_argument("--cpus", type=positive_integer, default=64)
    parser.add_argument("--mem", default="128G")
    parser.add_argument("--walltime", type=walltime, default="06:00:00")
    parser.add_argument("--exclude", default="")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(supplied)
    if not 0 <= args.seed < 2**32:
        parser.error("Seed must be a nonnegative 32-bit integer")
    if args.gpus * args.workers_per_gpu * args.threads_per_worker > args.cpus:
        parser.error("Rollout worker threads exceed allocated CPUs")
    if not re.fullmatch(r"[1-9][0-9]*[KMGTP]?", args.mem):
        parser.error("Invalid memory quantity")
    validate_resources(args.partition, args.gpu_type, args.exclude)
    site = read_site(args.site)
    repo = absolute_path(site.get("STMEM_REPO_ROOT", REPO), REPO)
    args.source_repo = absolute_path(args.source_repo or repo, repo)
    for name in ("checkpoint", "router_checkpoint", "study_manifest", "config"):
        setattr(args, name, absolute_path(getattr(args, name), repo))
    generated = repo / "hpc/generated" / args.name
    path = generated / "plan.json"
    if args.stage == "status":
        result = status(read_json(path)) if path.is_file() else {"status": "not_prepared", "plan": str(path)}
        print(json.dumps(result, indent=2))
        return
    generated.mkdir(parents=True, exist_ok=True)
    with (generated / ".launcher.lock").open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.is_file():
            plan = read_json(path)
            explicit = {value.split("=", 1)[0] for value in supplied if value.startswith("--")}
            requested = launch_options(args)
            for key, value in plan["launch_options"].items():
                if "--" + key.replace("_", "-") in explicit and requested[key] != value:
                    raise ValueError(f"Immutable --{key.replace('_', '-')} differs; choose another --name")
        else:
            plan = render_plan(args, repo, site, generated)
            immutable_json(path, plan)
        validate_plan(plan)
        progress = status(plan)
        if args.submit:
            if completed(plan):
                progress["submission"] = "complete_skipped"
            else:
                active = active_user_job_ids() if args.resume else set()
                progress["submission"] = submit_job(plan["job_plan"], resume=args.resume, active=active)
        print(json.dumps({**plan, "progress": progress}, indent=2))
        if not args.submit:
            print("Dry-run: one bounded router PPO allocation is ready; add --submit to launch.")


if __name__ == "__main__":
    main()
