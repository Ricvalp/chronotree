#!/usr/bin/env python3
"""Bounded structural latency diagnostic, NOT a real-task/quality evaluation.

Uses real teacher/student weights and their unchanged context/decoder paths,
but synthetic causal archive contents and (unless supplied) an initialized
utility router. Sampling histories up to the requested duration measures latency growth; it does
not execute a simulator episode. Shared perception is measured separately.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime, timezone
import json
import os
import random
from pathlib import Path
import statistics
import subprocess
from types import SimpleNamespace

import numpy as np
import torch

from stmem.config import source_revision
from stmem.evaluation.timing import DecisionTimer, process_memory
from stmem.evaluation.utility_router import UtilityOnlineRouter
from stmem.memory.hierarchy import Archive
from stmem.memory.records import leaf_record
from stmem.memory.utility_routing import build_scorer
from stmem.models.policy import Evidence
from stmem.training.runtime import load_policy
from stmem.training.checkpoints import file_sha256


def gpu_processes():
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory", "--format=csv"],
        capture_output=True, text=True, check=False,
    )
    return result.stdout.strip()


def make_records(frame_index, width, count, generator, *, current=False):
    contents = torch.randn(count, width, generator=generator)
    anchors = torch.rand(count, 3, generator=generator) * torch.tensor([.8, .6, .5])
    return [leaf_record(f"{'current' if current else 'history'}:{frame_index}:{i}",
                        contents[i], anchors[i], frame_index / 10., "execution", "visual")
            for i in range(count)]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--router", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", default="0,0.8,1.6,3.2,8,16,24,32,40,48,56,60,64.8")
    parser.add_argument("--readers", nargs="+", default=["FULL", "TREE", "FLAT"],
                        choices=["FULL", "TREE", "FLAT"])
    parser.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--flow-steps", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--router-seed", type=int)
    parser.add_argument("--order", choices=("forward", "shuffled"), default="forward",
                        help="Shuffle history lengths within each timing round to reduce time/load confounding")
    parser.add_argument("--order-seed", type=int, default=614)
    args = parser.parse_args()
    times = sorted(set(float(x) for x in args.seconds.split(",")))
    if not times or times[0] != 0 or max(times) > 130:
        parser.error("Bounded diagnostic requires first time zero and history times in [0,130] seconds")
    if args.repeats < 1 or args.warmups < 0 or args.flow_steps < 1:
        parser.error("Invalid timing repeat/step count")
    if any(not np.isfinite(t) or abs(t * 10 - round(t * 10)) > 1e-6 or round(t * 10) % 8 for t in times):
        parser.error("Choose finite times at eight-frame (0.8-second) boundaries")
    if (args.output / "samples.jsonl").exists():
        parser.error("Use a fresh output directory to avoid mixing timing samples")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(20261203)
    teacher, ts = load_policy(args.teacher, "cuda")
    student, ss = load_policy(args.student, "cuda")
    for model in (teacher, student):
        model.eval().requires_grad_(False)
    for key in ("width", "horizon", "layers", "heads", "block_size", "visual_tokens", "current_tokens"):
        if ts["config"]["model"][key] != ss["config"]["model"][key]:
            raise ValueError(f"Model shape mismatch: {key}")
    m = ts["config"]["model"]
    if m["block_size"] != 8 or m["visual_tokens"] != 256 or m["current_tokens"] != 32:
        raise ValueError("Diagnostic assumes 32 historical leaves/frame and eight-frame blocks")
    if m["proprioception_mode"] != "none" or m["condition_on_previous_commands"]:
        raise ValueError("Diagnostic targets the frozen-vision no-proprio models")
    budget = 128
    protocol = {"budget": budget, "candidate_limit": 8, "packet_max_cost": 8,
                "flow_steps": args.flow_steps}
    if args.router:
        from stmem.training.utility_routers import load_utility_router
        scorer, router_state = load_utility_router(args.router, device="cuda")
        if any(reader.lower() != router_state["reader"].lower() for reader in args.readers if reader != "FULL"):
            raise ValueError("A trained router may only be used with its saved reader")
        protocol = {**router_state["utility_protocol"], "flow_steps": args.flow_steps}
        router_kind = "trained_weights; timing intervention only, no quality claim"
    else:
        if args.router_seed is not None:
            torch.manual_seed(args.router_seed)
        scorer = build_scorer(m["width"], 128).cuda().eval().requires_grad_(False)
        router_kind = "initialized same-architecture proxy; NOT the trained router"
    routers = {reader: UtilityOnlineRouter(scorer, reader=reader, budget=budget,
                                           protocol=protocol, controller="packet")
               for reader in args.readers if reader != "FULL"}
    generator = torch.Generator().manual_seed(73)
    current = SimpleNamespace(proprio=torch.zeros(15), previous_action=torch.zeros(8),
                              action_available=False)
    current_records = [r.to("cuda") for r in make_records(0, m["width"], 32, generator, current=True)]
    text = teacher.text_encoder("Fill the bin, then press the button.").detach()
    noise = torch.randn(m["horizon"], 8, device="cuda")
    archive = Archive()
    rows = []
    metadata = {
        "scope": "synthetic structural latency estimate; no simulator and no policy-quality measurement",
        "history": "counting-task-shaped archive, no conditioning video; 10Hz,32leaves/frame",
        "last_history_seconds": max(times), "execute_targets": 8, "replan_interval_seconds": .8,
        "horizon": m["horizon"], "history_leaves_per_frame": 32, "retained_observation_hz": 10,
        "current_tokens": 32, "budget": budget, "timing_pid": os.getpid(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "sample_order": args.order, "sample_order_seed": args.order_seed,
        "sample_history_seconds": times,
        "router_checkpoint": str(args.router.resolve()) if args.router else None,
        "router_initialization_seed_override": args.router_seed,
        "router": router_kind, "router_protocol": protocol,
        "teacher_checkpoint": str(args.teacher.resolve()), "teacher_step": ts["step"],
        "student_checkpoint": str(args.student.resolve()), "student_step": ss["step"],
        "teacher_sha256": file_sha256(args.teacher), "student_sha256": file_sha256(args.student),
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "source": source_revision(),
        "precision": args.precision, "encoder_precision": "measured separately",
        "flow_steps": args.flow_steps, "cpu_threads": args.cpu_threads,
        "gpu_processes_before": gpu_processes(), "repeats": args.repeats, "warmups": args.warmups,
        "excluded": ["reset conditioning", "RGBD preprocessing and CLIP", "current and historical encoding",
                     "new-block construction", "simulator physics/rendering"],
        "included": ["router archive-index construction", "packet proposal and repeated scoring",
                     "selected-record CPU-to-GPU transfer", "metadata adapter", "FM decode",
                     "archive storage accounting and process-memory instrumentation"],
    }
    del ts, ss
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    added_frames = 0
    snapshots = {}
    for t in times:
        nframes = round(t * 10)
        while added_frames < nframes:
            records = []
            for frame in range(added_frames, added_frames + 8):
                records.extend(make_records(frame, m["width"], 32, generator))
            archive.add_block(records, f"block:{added_frames}")
            added_frames += 8
        # Records and completed blocks are immutable. Copy only structural maps/lists
        # so the same physical archive prefix can be timed in any order.
        snapshots[t] = Archive(forests={key: list(value) for key, value in archive.forests.items()},
                               completed_blocks=dict(archive.completed_blocks))
    jobs = []
    if args.order == "forward":
        jobs = [(t, repeat) for t in times for repeat in range(-args.warmups, args.repeats)]
    else:
        order_rng = random.Random(args.order_seed)
        for repeat in range(args.repeats):
            shuffled = list(times)
            order_rng.shuffle(shuffled)
            for t in shuffled:
                if repeat == 0:
                    jobs.extend((t, warmup) for warmup in range(-args.warmups, 0))
                jobs.append((t, repeat))
    print(json.dumps({"event": "archives_ready", "history_seconds": times,
                      "maximum_leaves": len(archive.leaves), "timing_order": args.order}), flush=True)
    for t, repeat in jobs:
        archive = snapshots[t]
        observed_now = [replace(record, time_min=t, time_max=t, time_anchor=t) for record in current_records]
        evidence = Evidence(archive, observed_now, text, current,
                            {"conditioning": 0., "execution": t})
        # Alternate method order so both readers and FULL see interleaved load.
        order = args.readers if repeat % 2 == 0 else list(reversed(args.readers))
        for reader in order:
            started_utc = datetime.now(timezone.utc).isoformat()
            model = teacher if reader == "FULL" else student
            autocast = torch.autocast("cuda", dtype=torch.bfloat16) if args.precision == "bf16" else nullcontext()
            with DecisionTimer("cuda") as timer:
                with timer.component("routing"):
                    selection = None if reader == "FULL" else routers[reader].select(evidence, seed=73)
                    records = archive.leaves if selection is None else selection.records
                with autocast:
                    with timer.component("transfer_and_adapter"):
                        context, bias = model.context(evidence, records)
                    with timer.component("flow_decode"):
                        actions = model.normalizer.denormalize(
                            model.decoder.integrate(context, bias, steps=args.flow_steps, noise=noise))
                with timer.component("storage_accounting"):
                    archive_bytes = archive.storage_bytes
                    process_memory()
            if not torch.isfinite(actions).all():
                raise ValueError("Nonfinite timing output")
            if reader != "FULL" and sum(r.count for r in records) != len(archive.leaves):
                raise ValueError("Reader lost exact historical coverage")
            if reader != "FULL" and Counter(leaf for record in records for leaf in record.leaf_ids) != Counter(r.node_id for r in archive.leaves):
                raise ValueError("Reader duplicated or omitted historical leaves")
            if repeat < 0:
                continue
            row = {"history_seconds": t, "history_leaves": len(archive.leaves), "reader": reader,
                   "repeat": repeat, "history_tokens": len(records), "context_tokens": len(context),
                   "archive_payload_bytes": archive_bytes, "started_utc": started_utc,
                   **timer.as_dict()}
            rows.append(row)
            with (args.output / "samples.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            print(json.dumps({"event": "sample", **row}), flush=True)
    # A two-minute episode replans at0,...,119.2s. The120s state is a
    # separately measured endpoint, not an extra action decision in that mean.
    grid = np.arange(0., max(times) - 1e-8, .8) if max(times) > 0 else np.asarray([0.])
    summary = {}
    for reader in args.readers:
        profile = []
        for t in times:
            selected = [r for r in rows if r["reader"] == reader and r["history_seconds"] == t]
            profile.append({"history_seconds": t,
                            "seconds": statistics.median(r["decision_seconds"] for r in selected),
                            "components": {k: statistics.median(r["component_seconds"][k] for r in selected)
                                           for k in ("routing", "transfer_and_adapter", "flow_decode", "storage_accounting")}})
        latencies = np.interp(grid, times, [r["seconds"] for r in profile])
        summary[reader] = {"profile": profile, "sampled_replan_count": len(grid),
                           "average_seconds": float(latencies.mean()), "end_seconds": profile[-1]["seconds"],
                           "average_hz": float(1 / latencies.mean()), "end_hz": 1 / profile[-1]["seconds"],
                           "average_components": {k: float(np.interp(grid, times, [r["components"][k] for r in profile]).mean())
                                                  for k in ("routing", "transfer_and_adapter", "flow_decode", "storage_accounting")}}
    metadata["gpu_processes_after"] = gpu_processes()
    metadata["average_replan_times_seconds"] = grid.tolist()
    result = {"metadata": metadata, "summary": summary,
              "averaging": f"median of repeats at each history length; interpolate to {len(grid)} equally spaced 0.8s replans before the endpoint; Hz=1/mean(latency)"}
    (args.output / "results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({"event": "complete", "summary": summary}), flush=True)


if __name__ == "__main__":
    main()
