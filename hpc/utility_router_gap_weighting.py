#!/usr/bin/env python3
"""One capped-gap TREE-preference ablation against a fixed completed 20k fit.

Labels, candidate exposure, initialization seed and training budget are adopted
from the unweighted comparison. This launcher never regenerates labels or
submits the other three fits. Only --submit contacts Slurm.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import fcntl
import json
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from hpc import utility_router_preferences as comparison  # noqa: E402
from hpc.plan import active_user_job_ids, read_site, sha256  # noqa: E402
from hpc.profile_memory import absolute_path, profile_name, walltime  # noqa: E402
from hpc.refinement_utility import measurement_hours  # noqa: E402
from hpc.utility_jobs import (  # noqa: E402
    current_source_snapshot, immutable_json, read_json, render_job,
    runtime_environment, submit_job, validate_resources,
)

SCHEMA = "utility_router_gap_weighting_hpc_v1"
FIT = "tree_preference"


def matched_manifests(baseline, weighted):
    """The objective weight and newly frozen source are the only differences."""
    left, right = deepcopy(baseline), deepcopy(weighted)
    left_comparison = left["protocol"]["preference_comparison"]
    right_comparison = right["protocol"]["preference_comparison"]
    if left_comparison.get("pair_weight") != "equal" or right_comparison.get("pair_weight") != "capped_gap":
        raise ValueError("Compare an equal-weight baseline with a capped-gap preference fit")
    if right_comparison.get("gap_weighting") != {
        "reference": "fit_informative_within_context_pairs", "quantile": .75,
        "min_weight": .25, "max_weight": 4., "normalization": "sum_weights_in_batch",
    }:
        raise ValueError("Capped-gap weighting protocol differs from this fixed ablation")
    right_comparison.pop("gap_weighting")
    right_comparison["pair_weight"] = "equal"
    for value in (left, right):
        for key in ("source", "experiment_id", "note"):
            value.pop(key, None)
    if left != right:
        raise ValueError("Weighted fit changed labels, sampling, seed, budget or another baseline setting")


def baseline_inputs(path):
    """Validate the old comparison under its original exported runtime."""
    plan = read_json(path)
    if plan.get("schema") != comparison.SCHEMA or FIT not in plan.get("fits", {}):
        raise ValueError("Baseline must be an existing matched preference comparison")
    comparison.validate_plan(plan)
    verified = comparison.verified_fits(plan, [FIT])[FIT]
    manifest = read_json(plan["manifest"])
    if (manifest["protocol"]["preference_comparison"].get("pair_weight") != "equal"
            or manifest["protocol"]["fit"]["steps"] != 20000 or verified["step"] != 20000):
        raise ValueError("This ablation requires the completed unweighted 20k TREE preference baseline")
    return plan, manifest, verified


def render_plan(args, repo, site, generated):
    from stmem.training.utility_router_preferences import build_manifest

    baseline_path = repo / "hpc/generated" / args.baseline_name / "plan.json"
    if not baseline_path.is_file():
        raise ValueError(f"Completed baseline plan is missing: {baseline_path}")
    baseline, old, baseline_fit = baseline_inputs(baseline_path)
    source_repo = absolute_path(getattr(args, "source_repo", None) or repo, repo)
    code_root = current_source_snapshot(source_repo, generated)
    receipt = read_json(code_root / ".utility-source.json")
    source = {"git": receipt["git"], "source_sha256": receipt["source_sha256"], "dirty": False}
    options = old["protocol"]["fit"]
    manifest = build_manifest(
        old["study"]["path"], read_json(old["study"]["path"]), old["parent_runtime"], source,
        steps=options["steps"], batch=options["batch"], seed=old["protocol"]["seed"],
        margin=old["protocol"]["preference_comparison"]["margin"], pair_weight="capped_gap",
    )
    matched_manifests(old, manifest)
    output = repo / "runs" / args.name
    manifest_path = output / "manifest.json"
    immutable_json(manifest_path, manifest)
    python = site.get("STMEM_PYTHON") or str(repo / ".venv/bin/python")
    baseline_output = Path(baseline["fits"][FIT]["output"])
    # Keep both the original source/data guards and the exact baseline endpoint.
    # No mutable last.pt from an actively training policy is used here.
    inputs = dict(read_json(baseline["fits"][FIT]["job"])["inputs"])
    for path in (
        baseline_path, Path(baseline["manifest"]), manifest_path,
        Path(baseline_fit["checkpoint"]), baseline_output / "complete.json",
        baseline_output / "evaluation/summary.json", baseline_output / "evaluation/choices.json",
        baseline_output / "evaluation/identity.json",
    ):
        inputs[str(path)] = sha256(path)
    directory = output / "fits" / FIT
    base = [python, "-u", "-m", "stmem.training.utility_router_preferences", "--manifest", str(manifest_path),
            "--reader", "TREE", "--objective", "preference", "--output", str(directory), "--device", "cuda"]
    job_path, job = render_job(
        generated, "fit_tree_gap_weighted", repo=repo, code_root=code_root, python=python, site=site,
        commands=[[*base, "--mode", "train", "--resume", "--max-hours", measurement_hours(args.walltime)],
                  [*base, "--mode", "evaluate"]],
        inputs=inputs, partition=args.partition, gpu_type=args.gpu_type, cpus=args.cpus,
        mem=args.mem, walltime=args.walltime, exclude=args.exclude,
        outputs=[directory / "complete.json", directory / "evaluation/summary.json"],
    )
    return {
        "schema": SCHEMA, "name": args.name, "baseline_name": args.baseline_name,
        "baseline_plan": str(baseline_path), "baseline_plan_sha256": sha256(baseline_path),
        "baseline_fit": baseline_fit, "manifest": str(manifest_path), "manifest_sha256": sha256(manifest_path),
        "experiment_id": manifest["experiment_id"], "repo": str(repo), "source_repo": str(source_repo), "python": python,
        "code_root": str(code_root), "output": str(output),
        "fits": {FIT: {"reader": "TREE", "objective": "preference", "output": str(directory),
                       "job": str(job_path), "resources": job["resources"]}},
        "launch_options": {**{key: getattr(args, key) for key in (
            "baseline_name", "partition", "gpu_type", "cpus", "mem", "walltime", "exclude")},
                           "source_repo": str(source_repo)},
        "matched_fit": {"steps": options["steps"], "batch": options["batch"], "seed": old["protocol"]["seed"],
                        "sampler": manifest["protocol"]["preference_comparison"]["sampler"]},
        "scope": "One TREE-only weighting ablation; not a new TREE-versus-FLAT comparison or robot-success result",
    }


def validate_plan(plan):
    if plan.get("schema") != SCHEMA or set(plan.get("fits", {})) != {FIT}:
        raise ValueError("Expected the single TREE preference gap-weighting plan")
    path = Path(plan["baseline_plan"])
    if not path.is_file() or sha256(path) != plan["baseline_plan_sha256"]:
        raise ValueError("Frozen baseline plan changed")
    comparison.validate_plan(plan)
    baseline = read_json(path)
    matched_manifests(read_json(baseline["manifest"]), read_json(plan["manifest"]))


def report(plan):
    """Paired confirmation outcomes at the fixed 20k endpoint, no selection."""
    from stmem.training.checkpoints import atomic_json
    from stmem.training.utility_routers import paired_episode_interval

    validate_plan(plan)
    baseline, _, baseline_fit = baseline_inputs(plan["baseline_plan"])
    if baseline_fit != plan["baseline_fit"]:
        raise ValueError("Verified baseline endpoint differs from the frozen ablation")
    weighted_fit = comparison.verified_fits(plan, [FIT])[FIT]
    summaries, choices = {}, {}
    for name, fit in (("baseline", baseline["fits"][FIT]), ("weighted", plan["fits"][FIT])):
        folder = Path(fit["output"]) / "evaluation"
        summaries[name] = read_json(folder / "summary.json")
        rows = read_json(folder / "choices.json")
        keyed = {(row["task"], row["episode_id"], row["state_id"], row["context_id"]): row for row in rows}
        if len(keyed) != len(rows):
            raise ValueError("Duplicate held-out routing contexts")
        choices[name] = keyed
    if choices["baseline"].keys() != choices["weighted"].keys():
        raise ValueError("Baseline and weighted held-out contexts differ")
    paired = [{**choices["weighted"][key], "weighted_minus_baseline":
               choices["weighted"][key]["selected_confirmation_packet_gain"]
               - choices["baseline"][key]["selected_confirmation_packet_gain"]}
              for key in choices["baseline"]]
    interval = paired_episode_interval(paired, "weighted_minus_baseline", seed=20261117)
    if interval is None:
        raise ValueError("No held-out routing contexts were evaluated")
    result = {
        "status": "complete", "experiment_id": plan["experiment_id"],
        "baseline_fit": baseline_fit, "weighted_fit": weighted_fit,
        "weighted_minus_baseline_packet_gain": interval, "fits": summaries,
        "scope": "All held-out contexts; expert-FM packet utility, not closed-loop task success",
    }
    output = Path(plan["output"])
    atomic_json(result, output / "summary.json")
    (output / "report.md").write_text("\n".join([
        "# Capped-gap TREE preference ablation", "", result["scope"] + ".", "",
        "Both runs use the same fitting labels, seed, candidate pairs and 20k-step budget.",
        "Only the preference loss weights change. Both evaluated checkpoints are the fixed final endpoints.", "",
        "| Contrast | Selected gain difference | 95% episode interval |",
        "|---|---:|---:|",
        f"| Weighted minus equal-weight TREE preference | {interval['mean']:.6g} | "
        f"[{interval['low']:.6g}, {interval['high']:.6g}] |", "",
        "Positive values favor weighting. All contexts, including near ties and harmful refinements, remain included.",
        "Intervals resample episodes within tasks; they are not independent training-seed replication.",
        "Confirmation measurements never determine weights or select a checkpoint.", "",
    ]))
    return result


def main(argv=None):
    supplied = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--dry-run", action="store_true")
    actions.add_argument("--submit", action="store_true")
    parser.add_argument("--site", type=Path, default=REPO / "hpc/site_b200_4gpu.env")
    parser.add_argument("--source-repo", type=Path,
                        help="Committed implementation checkout; artifact/data paths still use the site repository")
    parser.add_argument("--baseline-name", type=profile_name, default="utility_router_std95k_preferences_20k")
    parser.add_argument("--name", type=profile_name, default="utility_router_std95k_preferences_20k_tree_gap_weighted")
    parser.add_argument("--stage", choices=("fit", "status", "report"), default="fit")
    parser.add_argument("--partition", default="aiq")
    parser.add_argument("--gpu-type", default="b200")
    parser.add_argument("--cpus", type=int, default=4)
    parser.add_argument("--mem", default="16G")
    parser.add_argument("--walltime", type=walltime, default="04:00:00")
    parser.add_argument("--exclude", default="")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(supplied)
    if args.cpus < 1:
        parser.error("CPU count must be positive")
    validate_resources(args.partition, args.gpu_type, args.exclude)
    site = read_site(args.site)
    repo = absolute_path(site.get("STMEM_REPO_ROOT", REPO), REPO)
    args.source_repo = str(absolute_path(args.source_repo or repo, repo))
    generated = repo / "hpc/generated" / args.name
    plan_path = generated / "plan.json"
    if args.stage == "status":
        result = comparison.status(read_json(plan_path)) if plan_path.is_file() else {
            "status": "not_prepared", "plan": str(plan_path)}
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
                raise ValueError("Prepare and finish the weighted fit before requesting its report")
            plan = render_plan(args, repo, site, generated)
            immutable_json(plan_path, plan)
        validate_plan(plan)
        progress = comparison.status(plan)
        complete = progress["status"] == "complete"
        if complete:
            progress["verified_fits"] = comparison.verified_fits(plan, [FIT])
        if args.stage == "report":
            if not complete:
                raise ValueError("Weighted training and offline evaluation must complete before reporting")
            code = ("import json,sys; from hpc.utility_router_gap_weighting import report; "
                    "result=report(json.load(open(sys.argv[1]))); "
                    "print(json.dumps({'status':result['status'],'experiment_id':result['experiment_id']}))")
            subprocess.run([plan["python"], "-c", code, str(plan_path)], cwd=plan["code_root"],
                           env=runtime_environment(plan["code_root"], cpu=True), check=True)
            print(json.dumps({"status": "complete", "report": str(Path(plan["output"]) / "report.md")}, indent=2))
        else:
            if args.submit:
                active = active_user_job_ids() if args.resume and not complete else set()
                progress["submission"] = "complete_skipped" if complete else submit_job(
                    plan["fits"][FIT]["job"], resume=args.resume, active=active)
            print(json.dumps({**plan, "progress": progress}, indent=2))
            if not args.submit:
                print("Dry-run: one typed-B200 weighted TREE fit is ready; add --submit to launch.")


if __name__ == "__main__":
    main()
