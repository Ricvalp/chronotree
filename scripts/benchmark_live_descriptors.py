#!/usr/bin/env python3
"""Replay the live student's descriptor reads and transfers on two ranks."""
from __future__ import annotations

import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import time

import torch
import torch.distributed as dist

from scripts.live_descriptor_staging import stage_sample
from scripts.live_descriptor_trace import build_trace
from stmem.config import load_config
from stmem.data.feature_cache import FEATURE_DIM
from stmem.data.feature_prefetch import (
    DescriptorPrefetch, feature_io_metrics, reset_feature_io_metrics, runtime_feature_io_settings,
)
from stmem.training.checkpoints import atomic_json, file_sha256


def gather(part):
    parts = [None] * dist.get_world_size()
    dist.all_gather_object(parts, part)
    return parts


def replay(trace, points, device, *, verify=False):
    checksum = hashlib.sha256() if verify else None
    for chunks in trace:
        with DescriptorPrefetch(chunks, point_count=points, device=device) as batches:
            for tensor in batches:
                if checksum is not None:
                    checksum.update(str(tuple(tensor.shape)).encode())
                    checksum.update(memoryview(tensor.cpu().numpy()).cast("B"))
                del tensor
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return checksum.hexdigest() if verify else None


def measure(report, trace, points, device, case, output):
    reset_feature_io_metrics()
    dist.barrier()
    start = time.perf_counter()
    replay(trace, points, device)
    seconds = time.perf_counter() - start
    parts = gather({"seconds": seconds, **feature_io_metrics()})
    slower_rank_seconds = max(p["seconds"] for p in parts)
    result = {
        "case": case, "seconds": slower_rank_seconds,
        "logical_GB_per_second": sum(p["bytes"] for p in parts) / 1e9 / slower_rank_seconds,
        "ranks": parts,
    }
    report["cases"].append(result)
    if dist.get_rank() == 0:
        atomic_json(report, output)
        print(json.dumps(result), flush=True)


def run(args, device):
    rank = dist.get_rank()
    cfg = load_config(args.config)
    points = cfg["model"]["points"]
    if rank == 0:
        print("Building the descriptor trace from the training sampler", flush=True)
    trace, metadata = build_trace(cfg, rank=rank, start_step=args.start_step, microbatches=args.microbatches)
    rows = {row for chunks in trace for group in chunks for row in group if row is not None}
    sizes = gather(sum(row.point_count * FEATURE_DIM * 2 for row in rows))
    if device.type == "cuda":
        # Initialize streams, transfers and pinned allocations without touching source files.
        max_rows = max(len(group) for chunks in trace for group in chunks)
        warm_rows = [torch.zeros((points, FEATURE_DIM), dtype=torch.float16)] * max_rows
        replay([[warm_rows, warm_rows]], points, device)
    report = {
        "status": "in_progress", "kind": "live_student_descriptor_replay", "node": socket.gethostname(),
        "device": device.type, "config": str(args.config.resolve()), "config_sha256": file_sha256(args.config),
        "zero_based_update": args.start_step, "microbatches_per_rank": args.microbatches,
        "trace_per_rank": gather(metadata), "feature_io": runtime_feature_io_settings(),
        "unique_descriptor_bytes_per_rank": sizes, "cases": [],
        "scope": "Descriptor delivery only. The first shared read has unknown OS cache state. "
                 "Repeats reuse the same positions. Scratch uses a freshly written sample. "
                 "Training overlaps reads with compute; these times are not optimizer-step times.",
    }
    for case in ("shared_first", "shared_repeat"):
        measure(report, trace, points, device, case, args.output)

    reset_feature_io_metrics()
    report["shared_sha256_per_rank"] = gather(replay(trace, points, device, verify=True))
    if args.scratch_root is None:
        report["scratch"] = {"status": "skipped", "reason": "No node-local directory supplied"}
    else:
        # Both ranks stage private copies on the same filesystem.
        free = min(gather(shutil.disk_usage(args.scratch_root).free))
        required = sum(sizes) + (1 << 30)
        if free < required:
            report["scratch"] = {"status": "skipped", "reason": "Insufficient free space",
                                 "required_bytes": required, "free_bytes": free}
        else:
            with stage_sample(rows, args.scratch_root) as (remap, info):
                local_trace = [[[remap[row] if row is not None else None for row in group]
                                for group in chunks] for chunks in trace]
                report["scratch"] = {"status": "staged", "root": str(args.scratch_root),
                                     "ranks": gather(info)}
                for case in ("scratch_after_copy", "scratch_repeat"):
                    measure(report, local_trace, points, device, case, args.output)
                reset_feature_io_metrics()
                local_hashes = gather(replay(local_trace, points, device, verify=True))
                if local_hashes != report["shared_sha256_per_rank"]:
                    raise ValueError("Scratch replay produced different descriptor tensors")
                report["scratch"].update(status="verified", sha256_per_rank=local_hashes)
    report["status"] = "complete"
    if rank == 0:
        atomic_json(report, args.output)
        print(f"Report: {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch-root", type=Path, help="Existing node-local directory for the sampled rows")
    parser.add_argument("--start-step", type=int, default=9, help="Zero-based optimizer update to replay")
    parser.add_argument("--microbatches", type=int, default=4, help="First N microbatches per rank at that update")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if int(os.environ.get("WORLD_SIZE", "1")) != 2 or int(os.environ.get("LOCAL_WORLD_SIZE", "1")) != 2:
        parser.error("Use torchrun with two processes on one node")
    if args.output.exists() or args.start_step < 0 or args.microbatches < 1:
        parser.error("Require a fresh output path, a nonnegative start step and at least one microbatch")
    if args.scratch_root is not None:
        if not args.scratch_root.is_dir():
            parser.error("Scratch directory must already exist")
        args.scratch_root = args.scratch_root.resolve()
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", timeout=timedelta(minutes=30))
    try:
        run(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
