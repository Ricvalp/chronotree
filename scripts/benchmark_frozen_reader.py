#!/usr/bin/env python3
"""Replay a frozen student's ordered two-rank input pipeline without training.

Run with torchrun --standalone --nproc-per-node=2, or use the matching Slurm
wrapper. Each case sees the same sampler positions, warmup and measured steps.
The two ranks rendezvous after each batch as they would during DDP. Timings
include CPU batching, interprocess transfer and (on GPU nodes) host pinning.
They exclude model computation and CUDA transfers. OS page caches are retained.
"""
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

import numpy as np
import psutil
import torch
import torch.distributed as dist
import yaml

from stmem.config import dependency, digest, source_revision, uses_live_student_tokenizer, validate_config
from stmem.data.cache import FrozenCache
from stmem.data.packed_arrays import validate_packed_arrays
from stmem.training.cached_loader import CachedPolicyBatchLoader
from stmem.training.checkpoints import atomic_json, file_sha256
from stmem.training.data import TrainingData
from stmem.training.utility_study import restrict_training_pool


def output_digest(batches):
    """Fingerprint a complete update outside the timed interval."""
    result = hashlib.sha256()
    for batch in batches:
        result.update(str((batch.positions, batch.history_lengths, batch.refinement_counts)).encode())
        tensors = [getattr(bank, name) for bank in (batch.current, batch.history)
                   for name in ("content", "metadata", "valid", "log_count")]
        tensors.extend((batch.target_chunk, batch.target_valid, batch.text, batch.current_state,
                        batch.clocks, batch.history_leaf_counts))
        if batch.refinement_rows is not None:
            tensors.append(batch.refinement_rows)
        for tensor in tensors:
            value = tensor.numpy()
            result.update(str((value.shape, value.dtype)).encode())
            if value.size:
                result.update(memoryview(np.ascontiguousarray(value)).cast("B"))
    return result.hexdigest()


def memory_snapshot():
    process = psutil.Process()
    rss = 0
    for item in [process, *process.children(recursive=True)]:
        try:
            rss += item.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return rss, shutil.disk_usage("/dev/shm").used


def run_case(data, cache, args, backend, workers, rank):
    if backend == "packed":
        os.environ["STMEM_PACKED_ARRAYS_ROOT"] = str(args.packed_root)
    else:
        os.environ.pop("STMEM_PACKED_ARRAYS_ROOT", None)
    train = data.cfg["training"]
    batch = train["effective_batch"]
    loader = CachedPolicyBatchLoader(
        data, cache, start=args.start_step, steps=args.start_step + args.warmup + args.steps,
        batch=batch, rank=rank, world=2, workers=workers, microbatch=min(train["microbatch"], batch // 2),
        pin_memory=torch.cuda.is_available(), prefetch_factor=train.get("prefetch_factor", 1),
    )
    waits = []
    rss_peak = shm_peak = 0
    dist.barrier()
    started = time.perf_counter()
    with loader:
        for i in range(args.warmup + args.steps):
            step = args.start_step + i
            if i == args.warmup:
                measured_start = time.perf_counter()
            reading = time.perf_counter()
            batches = list(loader.read_update(step))
            wait = time.perf_counter() - reading
            if i >= args.warmup:
                waits.append(wait)
            if i % 32 == 0:
                rss, shm = memory_snapshot()
                rss_peak = max(rss_peak, rss)
                shm_peak = max(shm_peak, shm)
            dist.barrier()
            if rank == 0 and (i + 1) % 100 == 0:
                print(json.dumps({"phase": "reading", "backend": backend, "workers_per_rank": workers,
                                  "completed": i + 1, "including_warmup": True}), flush=True)
        elapsed = time.perf_counter() - measured_start
        checksum = output_digest(batches)
    return dict(wait=waits, seconds=elapsed, warmup_seconds=measured_start - started, digest=checksum,
                sampled_peak_rss_bytes=rss_peak, sampled_peak_shm_bytes=shm_peak)


def summarize_case(parts, steps, batch):
    waits = np.max([part["wait"] for part in parts], axis=0)
    wall = max(part["seconds"] for part in parts)
    return {
        "measured_updates": steps, "seconds": wall, "seconds_per_update": wall / steps,
        "examples_per_second": steps * batch / wall, "mean_rank_max_wait_seconds": float(waits.mean()),
        "p95_rank_max_wait_seconds": float(np.percentile(waits, 95)),
        "mean_wait_seconds_per_rank": [float(np.mean(part["wait"])) for part in parts],
        "warmup_and_worker_startup_seconds": max(part["warmup_seconds"] for part in parts),
        "sampled_peak_rss_bytes_per_rank_with_workers": [part["sampled_peak_rss_bytes"] for part in parts],
        "sampled_peak_node_shm_used_bytes": max(part["sampled_peak_shm_bytes"] for part in parts),
        "final_batch_sha256_per_rank": [part["digest"] for part in parts],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Rendered frozen student's config.yaml")
    parser.add_argument("--packed-root", type=Path, required=True, help="Complete packed-array cache")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, nargs="+", default=[16, 24], help="Processes per rank")
    parser.add_argument("--warmup", type=int, default=64)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--start-step", type=int, default=0, help="Zero-based optimizer-step input position")
    args = parser.parse_args()
    if int(os.environ.get("WORLD_SIZE", 1)) != 2:
        parser.error("Use torchrun --standalone --nproc-per-node=2")
    if min(args.steps, args.warmup) < 1 or args.start_step < 0 or min(args.workers) < 0:
        parser.error("Warmup and measured steps must be positive; workers and start-step must be nonnegative")
    if not args.packed_root.is_dir() or args.output.exists():
        parser.error("Require an existing packed root and a fresh output file")
    args.packed_root = args.packed_root.resolve()
    cfg = yaml.safe_load(args.config.read_text())
    validate_config(cfg)
    if (cfg["stage"] != "compact" or uses_live_student_tokenizer(cfg) or
            not cfg["training"].get("hierarchy_cache_root") or cfg["training"]["effective_batch"] % 2):
        parser.error("Expected a frozen-tokenizer compact run with a packed hierarchy and an even batch size")
    torch.set_num_threads(1)
    if torch.cuda.is_available():
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo", timeout=timedelta(minutes=30))
    try:
        rank = dist.get_rank()
        if rank == 0:
            print(json.dumps({"phase": "loading_training_catalog", "config": str(args.config)}), flush=True)
        data = TrainingData(cfg)
        restrict_training_pool(data, cfg)
        cache = FrozenCache(cfg, dependency(cfg, "teacher"), data)
        packed = validate_packed_arrays(cache.root, cfg["training"]["hierarchy_cache_root"], args.packed_root)
        report = {"kind": "matched_frozen_student_loader_benchmark", "status": "in_progress",
                  "synthetic_diagnostic": data.synthetic, "config_sha256": digest(cfg),
                  "training_source_sha256": source_revision()["source_sha256"],
                  "benchmark_sha256": file_sha256(__file__), "node": socket.gethostname(), "world_size": 2,
                  "packed_root": str(args.packed_root), "encoder_cache_id": cache.root.name,
                  "packed_manifest_digest": digest(packed), "pinned_memory": torch.cuda.is_available(),
                  "effective_batch": cfg["training"]["effective_batch"],
                  "microbatch": cfg["training"]["microbatch"], "prefetch_factor": cfg["training"]["prefetch_factor"],
                  "start_step": args.start_step, "warmup": args.warmup, "steps": args.steps, "cases": [],
                  "scope": "Loader-only; warmup excluded, OS caches retained. RSS sums can count shared pages "
                           "more than once. /dev/shm includes other activity on the node."}
        if rank == 0:
            atomic_json(report, args.output)
        reference = None
        for n, workers in enumerate(args.workers):
            # Alternate the order to temper OS-cache and unrelated node-load effects.
            for backend in (("packed", "hdf5") if n % 2 else ("hdf5", "packed")):
                if rank == 0:
                    print(json.dumps({"phase": "starting", "backend": backend, "workers_per_rank": workers}),
                          flush=True)
                part = run_case(data, cache, args, backend, workers, rank)
                parts = [None, None]
                dist.all_gather_object(parts, part)
                case = summarize_case(parts, args.steps, cfg["training"]["effective_batch"])
                if reference is None:
                    reference = case["final_batch_sha256_per_rank"]
                elif case["final_batch_sha256_per_rank"] != reference:
                    raise RuntimeError(f"Different final batch tensors for {backend}, {workers} workers/rank")
                case.update(backend=backend, workers_per_rank=workers)
                if rank == 0:
                    report["cases"].append(case)
                    atomic_json(report, args.output)
                    print(json.dumps(case), flush=True)
        if rank == 0:
            report["status"] = "complete"
            atomic_json(report, args.output)
            print(f"Report {args.output}", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
