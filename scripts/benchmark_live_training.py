#!/usr/bin/env python3
"""Prepare and compare two real, matched training runs of a live-tokenizer student."""
import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import socket
from statistics import mean

import yaml

from stmem.config import dependency, digest, load_config, run_dir, source_revision, validate_config
from stmem.training.checkpoints import atomic_json, file_sha256
from stmem.training.forks import schedule_steps
from stmem.vision.frozen import resolve_visual_features


CASES = ("shared", "staged")


def prepare(config: Path, output: Path, steps=12):
    config = config.resolve()
    output = output.resolve()
    if os.environ.get("STMEM_RUN_ROOT"):
        raise ValueError("Unset STMEM_RUN_ROOT to isolate the pilot from existing student directories")
    cfg = load_config(config)
    validate_config(cfg)
    training = cfg["training"]
    if (cfg.get("debug") or cfg["data"].get("synthetic") or cfg.get("stage") != "compact"
            or training.get("student_initialization") != "teacher_trainable_tokenizer"
            or resolve_visual_features(cfg)["mode"] != "clip_rn50_layer1"):
        raise ValueError("Supply the rendered real-data, teacher-initialized trainable-tokenizer student config")
    if type(steps) is not int or not 3 <= steps <= training["steps"]:
        raise ValueError("Use at least three updates within the original training budget")
    teacher = dependency(cfg, "teacher").resolve(strict=True)
    teacher_sha = file_sha256(teacher)
    source = source_revision()
    # Resolve the original teacher, schedule and data locations before changing the run root.
    cfg["checkpoints"]["teacher"] = str(teacher)
    for key in ("data_root", "cache_root"):
        cfg["paths"][key] = str(Path(cfg["paths"][key]).resolve())
    training.update(schedule_steps=schedule_steps(training), steps=steps, checkpoint_every=steps + 1,
                    checkpoint_steps=[], save_best_loss=False, log_every=1, attention_every=0,
                    periodic_rollouts={"enabled": False})
    cfg["tracking"].update(enabled=False, mode="disabled", system_stats=False, scenes={"enabled": False})
    output.mkdir(parents=True, exist_ok=False)
    plan = {"steps": steps, "seed": cfg["seed"], "effective_batch": training["effective_batch"],
            "base_config": str(config), "base_config_sha256": file_sha256(config),
            "teacher": str(teacher), "teacher_sha256": teacher_sha, "source_sha256": source["source_sha256"],
            "schedule_steps": training["schedule_steps"], "node": socket.gethostname(), "config_sha256": {}}
    for case in CASES:
        recipe = deepcopy(cfg)
        recipe["paths"]["run_root"] = str(output / case)
        recipe["checkpoints"]["compact"] = str(run_dir(recipe) / "selected.pt")
        validate_config(recipe)
        path = output / f"{case}.yaml"
        path.write_text(yaml.safe_dump(recipe, sort_keys=False))
        plan["config_sha256"][case] = file_sha256(path)
    atomic_json(plan, output / "plan.json")
    return plan


def read_json(path):
    return json.loads(path.read_text())


def window(rows):
    seconds = sum(r["step_seconds_max_rank"] for r in rows)
    if seconds <= 0 or not math.isfinite(seconds):
        raise ValueError("Invalid measured training duration")
    return {
        "first_step": rows[0]["step"], "last_step": rows[-1]["step"],
        "mean_step_seconds": seconds / len(rows),
        "mean_feature_wait_seconds": mean(r["feature_wait_seconds_max_rank"] for r in rows),
        "examples_per_second": sum(r["effective_batch"] for r in rows) / seconds,
    }


def report(output: Path):
    output = output.resolve()
    plan = read_json(output / "plan.json")
    staging = read_json(output / "staging.json")
    if staging["status"] != "ready" or not staging.get("path"):
        raise ValueError("Staging receipt is incomplete")
    cases = {}
    rows_by_case = {}
    manifests = {}
    for case in CASES:
        path = output / f"{case}.yaml"
        if file_sha256(path) != plan["config_sha256"][case]:
            raise ValueError(f"{case}: pilot recipe changed")
        cfg = yaml.safe_load(path.read_text())
        directory = run_dir(cfg)
        completion = read_json(directory / "complete.json")
        if (completion["status"] != "complete" or completion["completed_steps"] != plan["steps"]
                or completion["intended_steps"] != plan["steps"]):
            raise ValueError(f"{case}: incomplete training run")
        manifest = read_json(directory / "manifest.json")
        manifests[case] = manifest
        provenance = manifest["provenance"]
        if (manifest["source"]["source_sha256"] != plan["source_sha256"] or manifest.get("synthetic")
                or provenance["world_size"] != 2 or provenance["seed"] != plan["seed"]
                or provenance["dependencies"]["teacher"] != plan["teacher_sha256"]
                or provenance["effective_batch"] != plan["effective_batch"]
                or provenance["training"] != digest(cfg["training"])):
            raise ValueError(f"{case}: training provenance differs from the pilot plan")
        feature_io = manifest["feature_io"]
        expected_root = None if case == "shared" else staging["path"]
        if not feature_io["active"] or feature_io.get("cache_root_override") != expected_root:
            raise ValueError(f"{case}: trainer used unexpected descriptor source")
        rows = [json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines()]
        if [r["step"] for r in rows] != list(range(1, plan["steps"] + 1)):
            raise ValueError(f"{case}: missing, duplicate or out-of-order optimizer updates")
        wall = float((output / f"{case}_wall_seconds.txt").read_text())
        if not math.isfinite(wall) or wall <= 0:
            raise ValueError(f"{case}: invalid training process wall time")
        cases[case] = {"training_wall_seconds": wall,
                       "including_staging_seconds": wall + (staging["elapsed_seconds"] if case == "staged" else 0),
                       "windows": {"first_two": window(rows[:2]), "subsequent": window(rows[2:]),
                                   "all": window(rows)}}
        rows_by_case[case] = rows
    for key in ("provenance", "precision", "loader"):
        if manifests["shared"].get(key) != manifests["staged"].get(key):
            raise ValueError(f"Unmatched training manifests: {key}")

    paired = []
    for shared, staged in zip(rows_by_case["shared"], rows_by_case["staged"]):
        for key in ("feature_bytes_rank", "feature_transfer_bytes_rank", "effective_batch", "examples", "history_leaves_per_update_rank",
                    "learning_rate"):
            if shared[key] != staged[key]:
                raise ValueError(f"Unmatched {key} at update {shared['step']}")
        if shared["effective_batch"] != plan["effective_batch"] or shared["examples"] != shared["step"] * plan["effective_batch"]:
            raise ValueError(f"Unexpected sample count at update {shared['step']}")
        if not all(math.isfinite(r["training_action_loss"]) for r in (shared, staged)):
            raise ValueError(f"Nonfinite training loss at update {shared['step']}")
        paired.append({"step": shared["step"], "logical_feature_bytes_rank0": shared["feature_bytes_rank"],
                       "learning_rate": shared["learning_rate"], "shared_loss": shared["training_action_loss"],
                       "staged_loss": staged["training_action_loss"],
                       "shared_step_seconds": shared["step_seconds_max_rank"],
                       "staged_step_seconds": staged["step_seconds_max_rank"],
                       "shared_wait_seconds": shared["feature_wait_seconds_max_rank"],
                       "staged_wait_seconds": staged["feature_wait_seconds_max_rank"]})
    baseline, local = (cases[c]["windows"]["subsequent"]["mean_step_seconds"] for c in CASES)
    saved = baseline - local
    break_even = math.ceil(staging["elapsed_seconds"] / saved) if saved > 0 else None
    comparison = {"subsequent_speedup": baseline / local, "seconds_saved_per_update": saved,
                  "break_even_updates": break_even,
                  "projected_break_even_hours": baseline * break_even / 3600 if break_even is not None else None,
                  "max_absolute_loss_difference": max(abs(r["shared_loss"] - r["staged_loss"]) for r in paired)}
    result = {"status": "complete", "steps": plan["steps"], "node": plan["node"], "cases": cases,
              "staging": staging, "paired_steps": paired, "comparison": comparison,
              "scope": "One node, shared first, staged second using the same ordered updates. OS caches are retained. "
                       "Step times exclude checkpointing and startup. Break-even uses the observed staging cost "
                       "and assumes the average time saved after step two persists."}
    atomic_json(result, output / "report.json")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    setup = modes.add_parser("prepare")
    setup.add_argument("--config", type=Path, required=True)
    setup.add_argument("--output", type=Path, required=True)
    setup.add_argument("--steps", type=int, default=12)
    summary = modes.add_parser("report")
    summary.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.mode == "prepare":
        print(json.dumps(prepare(args.config, args.output, args.steps), indent=2))
    else:
        result = report(args.output)
        print(json.dumps({"cases": result["cases"], "comparison": result["comparison"],
                          "staging": result["staging"]}, indent=2))


if __name__ == "__main__":
    main()
