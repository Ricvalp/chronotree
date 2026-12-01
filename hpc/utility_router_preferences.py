#!/usr/bin/env python3
"""Launch matched regression/preference routers from unchanged expert-utility labels.

The old pilot is checked under its recorded source. This experiment owns a new
manifest, four independent fits and a separate source snapshot. Only --submit
contacts Slurm; filesystem status is read-only.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from hpc.plan import active_user_job_ids, read_site, sha256  # noqa: E402
from hpc.profile_memory import absolute_path, profile_name, walltime  # noqa: E402
from hpc.refinement_utility import measurement_hours  # noqa: E402
from hpc.utility_jobs import (  # noqa: E402
    current_source_snapshot, immutable_json, read_json, render_job, runtime_environment,
    submit_job, validate_resources,
)
from hpc.utility_routers import evaluation_study  # noqa: E402
from hpc.utility_source import verify_study_source  # noqa: E402

SCHEMA = "utility_router_preferences_hpc_v1"
VARIANTS = tuple((reader, objective) for reader in ("TREE", "FLAT")
                 for objective in ("regression", "preference"))


def render_plan(args, repo, site, generated):
    from stmem.training.utility_router_preferences import build_manifest

    pilot_path = repo / "hpc/generated" / args.pilot_name / "plan.json"
    if not pilot_path.is_file():
        raise ValueError(f"Original router pilot plan is missing: {pilot_path}")
    pilot = read_json(pilot_path)
    study = evaluation_study(pilot)
    code_root = current_source_snapshot(repo, generated)
    receipt = read_json(code_root / ".utility-source.json")
    original_receipt = Path(pilot["code_root"]) / ".utility-source.json"
    validation = {
        "status": "complete", "study_path": str(Path(pilot["study"]).resolve()),
        "study_sha256": sha256(Path(pilot["study"])), "experiment_id": study["experiment_id"],
        "source_sha256": study["source"]["source_sha256"], "source_receipt": str(original_receipt),
        "source_receipt_sha256": sha256(original_receipt), "code_root": pilot["code_root"],
        "pilot_plan": str(pilot_path), "pilot_plan_sha256": sha256(pilot_path),
    }
    validation_path = generated / "original_runtime_validation.json"
    immutable_json(validation_path, validation)
    parent_runtime = {"path": str(validation_path), "sha256": sha256(validation_path),
                      "source_sha256": study["source"]["source_sha256"], "code_root": pilot["code_root"]}
    source = {"git": receipt["git"], "source_sha256": receipt["source_sha256"], "dirty": False}
    manifest = build_manifest(pilot["study"], study, parent_runtime, source,
                              steps=args.steps, batch=args.batch, seed=args.seed, margin=args.margin)
    output = repo / "runs" / args.name
    manifest_path = output / "manifest.json"
    immutable_json(manifest_path, manifest)
    python = site.get("STMEM_PYTHON") or str(repo / ".venv/bin/python")
    inputs = {str(manifest_path): sha256(manifest_path), str(pilot_path): sha256(pilot_path),
              str(Path(pilot["study"])): sha256(Path(pilot["study"])),
              str(validation_path): sha256(validation_path), str(original_receipt): sha256(original_receipt),
              study["parent_manifest"]: study["parent_manifest_sha256"],
              study["student"]["checkpoint"]: study["student"]["sha256"],
              study["dependencies"]["teacher"]: study["dependencies"]["teacher_sha256"]}
    labels = Path(pilot["study"]).parent / "labels"
    for path in (labels / "identity.json", *sorted(labels.glob("worker_*.json"))):
        if not path.is_file():
            raise ValueError("Original pilot labels have no immutable completion identity")
        inputs[str(path)] = sha256(path)
    fits = {}
    for reader, objective in VARIANTS:
        name = f"{reader.lower()}_{objective}"
        directory = output / "fits" / name
        base = [python, "-u", "-m", "stmem.training.utility_router_preferences", "--manifest", str(manifest_path),
                "--reader", reader, "--objective", objective, "--output", str(directory), "--device", "cuda"]
        # --resume is safe for an empty output and preserves an interrupted fit.
        # A partial training exit stops the script before offline evaluation.
        commands = [[*base, "--mode", "train", "--resume", "--max-hours", measurement_hours(args.walltime)],
                    [*base, "--mode", "evaluate"]]
        job_path, job = render_job(generated, "fit_" + name, repo=repo, code_root=code_root, python=python,
                                  site=site, commands=commands, inputs=inputs, partition=args.partition,
                                  gpu_type=args.gpu_type, cpus=args.cpus, mem=args.mem, walltime=args.walltime,
                                  exclude=args.exclude, outputs=[directory / "complete.json",
                                                                directory / "evaluation/summary.json"])
        fits[name] = {"reader": reader, "objective": objective, "output": str(directory),
                      "job": str(job_path), "resources": job["resources"]}
    return {"schema": SCHEMA, "name": args.name, "pilot_name": args.pilot_name,
            "pilot_plan": str(pilot_path), "manifest": str(manifest_path), "manifest_sha256": sha256(manifest_path),
            "experiment_id": manifest["experiment_id"], "repo": str(repo), "python": python,
            "code_root": str(code_root), "output": str(output), "fits": fits,
            "launch_options": {key: getattr(args, key) for key in (
                "pilot_name", "steps", "batch", "seed", "margin", "partition", "gpu_type", "cpus", "mem", "walltime", "exclude")},
            "scope": "Four matched fitting objectives; no label regeneration, student training or final-partition use"}


def status(plan):
    """Read filesystem progress without exporting, mutating or contacting Slurm."""
    fits = {}
    for name, entry in plan["fits"].items():
        output = Path(entry["output"])
        complete_path, evaluation_path = output / "complete.json", output / "evaluation/summary.json"
        complete = read_json(complete_path) if complete_path.is_file() else None
        evaluation = read_json(evaluation_path) if evaluation_path.is_file() else None
        if complete and complete.get("experiment_id") != plan["experiment_id"]:
            raise ValueError(f"Fit {name} receipt belongs to another experiment")
        if evaluation and evaluation.get("experiment_id") != plan["experiment_id"]:
            raise ValueError(f"Fit {name} evaluation belongs to another experiment")
        if complete and evaluation and complete.get("status") == evaluation.get("status") == "complete":
            state = "complete"
        elif complete and complete.get("status") == "complete":
            state = "trained_evaluation_pending"
        elif (output / "partial.json").is_file():
            state = "partial"
        elif (output / "identity.json").is_file():
            state = "started"
        else:
            state = "not_started"
        fits[name] = {"status": state, "output": str(output),
                      "step": complete.get("completed_steps") if complete else None}
    return {"status": "complete" if all(fit["status"] == "complete" for fit in fits.values()) else "incomplete",
            "fits": fits, "note": "Filesystem progress; checkpoints and label identities are verified before reuse/report"}


def validate_plan(plan):
    path = Path(plan["manifest"])
    if not path.is_file() or sha256(path) != plan["manifest_sha256"]:
        raise ValueError("Preference comparison manifest changed")
    verify_study_source(plan["code_root"], path)
    inputs = {}
    for fit in plan["fits"].values():
        job = read_json(fit["job"])
        for name, expected in job["inputs"].items():
            if name in inputs and inputs[name] != expected:
                raise ValueError("Matched fit plans disagree on a frozen input")
            inputs[name] = expected
    if any(not Path(path).is_file() or sha256(Path(path)) != expected for path, expected in inputs.items()):
        raise ValueError("Frozen preference comparison input changed")


def verified_fits(plan, names=None):
    """Validate finished model+label+objective identities under the pinned runtime."""
    selected = list(plan["fits"]) if names is None else list(names)
    if set(selected) - set(plan["fits"]):
        raise ValueError("Unknown preference comparison fit")
    entries = {name: plan["fits"][name] for name in selected}
    code = ("import json,sys; from stmem.training.utility_router_preferences import completed_fit; "
            "entries=json.loads(sys.argv[2]); "
            "print(json.dumps({name:completed_fit(sys.argv[1],reader=value['reader'],"
            "objective=value['objective'],output=value['output']) for name,value in entries.items()}))")
    result = subprocess.run([plan["python"], "-c", code, plan["manifest"], json.dumps(entries)],
                            cwd=plan["code_root"], env=runtime_environment(plan["code_root"], cpu=True),
                            check=True, capture_output=True, text=True)
    verified = json.loads(result.stdout)
    if set(verified) != set(selected):
        raise ValueError("Pinned runtime did not validate every requested fit")
    return verified


def report(plan):
    """Pair objective choices at identical held-out contexts; no success claim."""
    from stmem.training.checkpoints import atomic_json
    from stmem.training.utility_routers import paired_episode_interval

    verified = verified_fits(plan)
    summaries, choices = {}, {}
    for name, entry in plan["fits"].items():
        directory = Path(entry["output"]) / "evaluation"
        summaries[name] = read_json(directory / "summary.json")
        rows = read_json(directory / "choices.json")
        keyed = {(row["task"], row["episode_id"], row["state_id"], row["context_id"]): row for row in rows}
        if len(keyed) != len(rows):
            raise ValueError("Duplicate development routing contexts")
        choices[name] = keyed
    comparisons = {}
    for reader in ("tree", "flat"):
        regression, preference = choices[reader + "_regression"], choices[reader + "_preference"]
        if regression.keys() != preference.keys():
            raise ValueError("Regression/preference evaluation contexts differ")
        paired = [{**preference[key], "preference_minus_regression":
                   preference[key]["selected_confirmation_packet_gain"] - regression[key]["selected_confirmation_packet_gain"]}
                  for key in regression]
        comparisons[reader] = paired_episode_interval(paired, "preference_minus_regression", seed=20261117)
    result = {"status": "complete", "experiment_id": plan["experiment_id"], "verified_fits": verified,
              "fits": summaries, "preference_minus_regression_packet_gain": comparisons,
              "scope": "Same held-out routing contexts; expert-FM utility, not closed-loop task success"}
    root = Path(plan["output"])
    atomic_json(result, root / "summary.json")
    lines = ["# Matched router regression/preference comparison", "", result["scope"] + ".", "",
             "Both targets use completed-packet supervision and the same frozen student, observations, candidates and fitting budget.",
             "", "| Reader | Preference minus regression selected gain | 95% episode interval |", "|---|---:|---:|"]
    for reader, values in comparisons.items():
        if values is None:
            raise ValueError("No matched development contexts were evaluated")
        lines.append(f"| {reader.upper()} | {values['mean']:.6g} | [{values['low']:.6g}, {values['high']:.6g}] |")
    lines += ["", "Positive values favor preference training. Intervals pair contexts and resample episodes within tasks; "
              "they do not represent independent training-seed replication.", "", "Full training and held-out selection curves remain in "
              "`fits/*/metrics.jsonl` and the `chronotree-routers` W&B project. Compare selected gains across objectives, "
              "not their raw regression versus pairwise training-loss scales.", ""]
    (root / "report.md").write_text("\n".join(lines))
    return result


def main(argv=None):
    supplied = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--dry-run", action="store_true")
    actions.add_argument("--submit", action="store_true")
    parser.add_argument("--site", type=Path, default=REPO / "hpc/site_b200_4gpu.env")
    parser.add_argument("--name", type=profile_name, default="utility_router_std95k_preferences")
    parser.add_argument("--pilot-name", type=profile_name, default="utility_router_std95k")
    parser.add_argument("--stage", choices=("fit", "status", "report"), default="fit")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--margin", type=float, default=1e-4)
    parser.add_argument("--partition", default="aiq")
    parser.add_argument("--gpu-type", default="b200")
    parser.add_argument("--cpus", type=int, default=4)
    parser.add_argument("--mem", default="16G")
    parser.add_argument("--walltime", type=walltime, default="02:00:00")
    parser.add_argument("--exclude", default="")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(supplied)
    if min(args.steps, args.batch, args.cpus) < 1 or not math.isfinite(args.margin) or args.margin < 0:
        parser.error("Use positive steps, batch and CPU counts and a finite nonnegative margin")
    validate_resources(args.partition, args.gpu_type, args.exclude)
    site = read_site(args.site)
    repo = absolute_path(site.get("STMEM_REPO_ROOT", REPO), REPO)
    generated = repo / "hpc/generated" / args.name
    plan_path = generated / "plan.json"
    if args.stage == "status":
        result = status(read_json(plan_path)) if plan_path.is_file() else {"status": "not_prepared", "plan": str(plan_path)}
        print(json.dumps(result, indent=2))
        return
    generated.mkdir(parents=True, exist_ok=True)
    with (generated / ".launcher.lock").open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if plan_path.is_file():
            plan = read_json(plan_path)
            explicit = {value.split("=", 1)[0] for value in supplied if value.startswith("--")}
            for key, value in plan["launch_options"].items():
                if "--" + key.replace("_", "-") in explicit and getattr(args, key) != value:
                    raise ValueError(f"Immutable --{key.replace('_', '-')} differs; choose another --name")
        else:
            if args.stage == "report":
                raise ValueError("Prepare and finish the comparison before requesting its report")
            plan = render_plan(args, repo, site, generated)
            immutable_json(plan_path, plan)
        validate_plan(plan)
        progress = status(plan)
        complete = [name for name, value in progress["fits"].items() if value["status"] == "complete"]
        if complete:
            progress["verified_fits"] = verified_fits(plan, complete)
        if args.stage == "report":
            if progress["status"] != "complete":
                raise ValueError("All four fits and offline evaluations must complete before reporting")
            code = ("import json,sys; from hpc.utility_router_preferences import report; "
                    "result=report(json.load(open(sys.argv[1]))); "
                    "print(json.dumps({'status':result['status'],'experiment_id':result['experiment_id']}))")
            subprocess.run([plan["python"], "-c", code, str(plan_path)], cwd=plan["code_root"],
                           env=runtime_environment(plan["code_root"], cpu=True), check=True)
            print(json.dumps({"status": "complete", "report": str(Path(plan["output"]) / "report.md")}, indent=2))
        else:
            if args.submit:
                active = active_user_job_ids() if args.resume else set()
                progress["submissions"] = {name: "complete_skipped" if name in complete else
                    submit_job(fit["job"], resume=args.resume, active=active) for name, fit in plan["fits"].items()}
            print(json.dumps({**plan, "progress": progress}, indent=2))
            if not args.submit:
                print("Dry-run: four independent typed-B200 fits are ready; add --submit to launch.")


if __name__ == "__main__":
    main()
