#!/usr/bin/env python3
"""Run a bounded expert-utility label reliability audit under the pilot runtime.

The diagnostic script is copied and hashed separately. Scientific model/data
code comes from the original pilot's immutable source export. Only --submit
contacts Slurm; the default renders an independent, resumable GPU array.
"""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from hpc.plan import read_site, sha256  # noqa: E402
from hpc.profile_memory import absolute_path, profile_name, walltime  # noqa: E402
from hpc.refinement_utility import measurement_hours  # noqa: E402
from hpc.utility_jobs import (  # noqa: E402
    immutable_json, read_json, render_job, runtime_environment, submit_job,
    validate_resources,
)
from hpc.utility_routers import completed, evaluation_study  # noqa: E402
from hpc.utility_source import verify_study_source  # noqa: E402

SCHEMA = "utility_label_reliability_hpc_v1"
OPTIONS = ("pilot_name", "states", "seed", "workers", "max_concurrent", "batch_size",
           "partition", "gpu_type", "cpus", "mem", "walltime", "exclude")


def command_args(plan):
    options = plan["launch_options"]
    return [plan["python"], "-u", plan["diagnostic_script"],
            "--study", plan["study"], "--output", plan["output"],
            "--states", str(options["states"]), "--seed", str(options["seed"]),
            "--workers", str(options["workers"]), "--batch-size", str(options["batch_size"])]


def render_plan(args, repo, site, generated):
    pilot_path = repo / "hpc/generated" / args.pilot_name / "plan.json"
    pilot = read_json(pilot_path)
    print(json.dumps({"event": "reliability_preparation", "phase": "validating_original_pilot",
                      "pilot": str(pilot_path)}), flush=True)
    study = evaluation_study(pilot)
    if not completed(pilot, "labels"):
        raise ValueError("The original pilot labels must finish before this diagnostic")
    print(json.dumps({"event": "reliability_preparation", "phase": "freezing_diagnostic_script"}), flush=True)
    source = REPO / "scripts/check_utility_label_reliability.py"
    fingerprint = sha256(source)
    script = generated / "diagnostic" / fingerprint / source.name
    script.parent.mkdir(parents=True, exist_ok=True)
    if script.exists() and sha256(script) != fingerprint:
        raise ValueError("Frozen diagnostic script changed")
    if not script.exists():
        script.write_bytes(source.read_bytes())
    output = repo / "runs" / args.name
    plan = {"schema": SCHEMA, "name": args.name, "pilot_plan": str(pilot_path),
            "study": pilot["study"], "code_root": pilot["code_root"],
            "python": site.get("STMEM_PYTHON") or str(repo / ".venv/bin/python"),
            "output": str(output), "diagnostic_script": str(script),
            "launch_options": {key: getattr(args, key) for key in OPTIONS},
            "scope": "Fixed fitting contexts; 4/8/16 discovery draws, independent fresh confirmation; no training"}
    identity = Path(pilot["study"]).parent / "labels/identity.json"
    inputs = {str(pilot_path): sha256(pilot_path), pilot["study"]: sha256(Path(pilot["study"])),
              str(script): fingerprint, str(identity): sha256(identity),
              study["student"]["checkpoint"]: study["student"]["sha256"],
              study["dependencies"]["teacher"]: study["dependencies"]["teacher_sha256"]}
    command = [*command_args(plan), "--worker-index", "@WORKER@", "--device", "cuda:0",
               "--max-hours", measurement_hours(args.walltime)]
    job_path, job = render_job(
        generated, "reliability", repo=repo, code_root=pilot["code_root"], python=plan["python"],
        site=site, commands=[command], inputs=inputs, partition=args.partition, gpu_type=args.gpu_type,
        cpus=args.cpus, mem=args.mem, walltime=args.walltime, workers=args.workers,
        max_concurrent=args.max_concurrent, exclude=args.exclude, outputs=[output],
    )
    plan.update(job=str(job_path), inputs=job["inputs"], resources=job["resources"])
    return plan


def status(plan):
    """Filesystem progress only, without checksumming the dataset or contacting Slurm."""
    workers = {}
    for index in range(plan["launch_options"]["workers"]):
        path = Path(plan["output"]) / f"worker_{index}.json"
        value = read_json(path) if path.is_file() else {"status": "not_started"}
        workers[str(index)] = {key: value[key] for key in ("status", "completed", "planned", "error")
                               if key in value}
    return {"status": "complete" if all(row["status"] == "complete" for row in workers.values()) else "incomplete",
            "workers": workers, "output": plan["output"],
            "note": "Filesystem progress; diagnostic provenance is verified by workers/report"}


def validate_plan(plan):
    verify_study_source(plan["code_root"], plan["study"])
    for path, expected in plan["inputs"].items():
        if not Path(path).is_file() or sha256(Path(path)) != expected:
            raise ValueError(f"Frozen reliability input changed: {path}")


def main(argv=None):
    supplied = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--submit", action="store_true")
    parser.add_argument("--site", type=Path, default=REPO / "hpc/site_b200_4gpu.env")
    parser.add_argument("--pilot-name", type=profile_name, default="utility_router_std95k")
    parser.add_argument("--name", type=profile_name, default="utility_router_std95k_label_reliability")
    parser.add_argument("--stage", choices=("measure", "status", "report"), default="measure")
    parser.add_argument("--states", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-concurrent", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--partition", default="aiq")
    parser.add_argument("--gpu-type", default="b200")
    parser.add_argument("--cpus", type=int, default=8)
    parser.add_argument("--mem", default="64G")
    parser.add_argument("--walltime", type=walltime, default="02:00:00")
    parser.add_argument("--exclude", default="")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(supplied)
    validate_resources(args.partition, args.gpu_type, args.exclude)
    if not 1 <= args.states <= 256 or not 1 <= args.workers <= min(args.states, 16):
        parser.error("Use 1..256 diagnostic states and 1..min(states,16) workers")
    if not 1 <= args.max_concurrent <= args.workers or min(args.cpus, args.batch_size) < 1 or args.seed < 0:
        parser.error("Use positive CPU/batch counts, a nonnegative seed and concurrency no larger than workers")
    site = read_site(args.site)
    repo = absolute_path(site.get("STMEM_REPO_ROOT", REPO), REPO)
    generated = repo / "hpc/generated" / args.name
    path = generated / "plan.json"
    if args.stage == "status":
        print(json.dumps(status(read_json(path)) if path.is_file() else
                         {"status": "not_prepared", "plan": str(path)}, indent=2))
        return
    generated.mkdir(parents=True, exist_ok=True)
    with (generated / ".launcher.lock").open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.is_file():
            plan = read_json(path)
            explicit = {value.split("=", 1)[0] for value in supplied if value.startswith("--")}
            for key, value in plan["launch_options"].items():
                if "--" + key.replace("_", "-") in explicit and getattr(args, key) != value:
                    raise ValueError(f"Immutable --{key.replace('_', '-')} changed; use a new --name")
        else:
            if args.stage == "report":
                raise ValueError("No reliability plan exists; prepare and run the measurements first")
            plan = render_plan(args, repo, site, generated)
            immutable_json(path, plan)
        validate_plan(plan)
        if args.stage == "report":
            subprocess.run([*command_args(plan), "--report-only"], cwd=plan["code_root"],
                           env=runtime_environment(plan["code_root"], cpu=True), check=True)
            return
        progress = status(plan)
        if args.submit and progress["status"] != "complete":
            progress["job_id"] = submit_job(plan["job"], resume=args.resume)
        print(json.dumps({**progress, "plan": str(path), "resources": plan["resources"]}, indent=2))
        if not args.submit:
            print("Dry-run only; --submit launches the independent diagnostic array.")


if __name__ == "__main__":
    main()
