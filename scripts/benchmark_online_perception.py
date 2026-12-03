#!/usr/bin/env python3
"""Bounded real-frame diagnostic of shared online perception/update overhead.

No simulation, optimization, or data/cache mutation. Uses genuine VideoUnmask
frames; cached descriptors isolate encoding, while raw RGB-D is separately
passed through the production online adapter and frozen CLIP extractor. The
combined replanning figure is explicitly an estimate, not a closed-loop result.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import statistics
import time

import h5py
import numpy as np
import torch

from stmem.config import source_revision
from stmem.data.center_sampling import center_counts, center_sampler_settings
from stmem.data.dataset import EpisodeDataset
from stmem.data.pointcloud import point_sampler_settings
from stmem.evaluation.robomme_adapter import OBSERVATION_FIELDS, RoboMMEAdapter
from stmem.memory.streaming import StreamingMemory
from stmem.training.checkpoints import atomic_json, file_sha256
from stmem.training.runtime import load_policy
from stmem.vision.frozen import FrozenCLIPFeatures


def measure(function, *, device, warmup, repeats):
    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    samples = []
    for iteration in range(warmup + repeats):
        synchronize()
        started = time.perf_counter()
        result = function()
        synchronize()
        elapsed = time.perf_counter() - started
        if iteration >= warmup:
            samples.append(elapsed)
        del result
    return {
        "count": len(samples), "seconds": samples,
        "mean_seconds": statistics.mean(samples),
        "median_seconds": statistics.median(samples),
        "p95_seconds": float(np.quantile(samples, 0.95)),
    }


def load_frames(args, cfg):
    cfg = deepcopy(cfg)
    cfg["model"]["visual_features"]["cache_dir"] = str(args.features.resolve())
    dataset = EpisodeDataset(
        args.prepared, tasks=["VideoUnmask"], horizon=cfg["model"]["horizon"],
        alignment_path=args.alignment, visual_features_config=cfg,
    )
    dataset.validate_preprocessing(cfg)
    episode_index = next(i for i, ref in enumerate(dataset.episodes) if ref.key == args.episode)
    stride = cfg["data"].get("observation_stride", 1)
    required = max(cfg["model"]["block_size"], args.execute_targets) + 1
    with h5py.File(args.prepared, "r") as handle:
        group = handle[args.episode]
        rows = np.flatnonzero(~np.asarray(group["source"]))
        indices = np.asarray(group["source_index"])[rows]
        positions = [i for i, index in enumerate(indices)
                     if index >= args.start_source_index and index % stride == 0][:required]
        if len(positions) != required:
            raise ValueError(f"Need {required} retained execution observations in the requested prefix")
        raw_indices = np.asarray(group["raw_index"])[rows[positions]].tolist()
    decisions = dataset.load_current_decisions(episode_index, positions)
    return [decision.current for decision in decisions], raw_indices


@torch.inference_mode()
def run(args):
    if args.output.exists():
        raise FileExistsError(f"Use a fresh output file: {args.output}")
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    policy, state = load_policy(args.checkpoint, args.device)
    policy.eval().requires_grad_(False)
    cfg, device = deepcopy(state["config"]), policy.device
    if cfg["model"].get("visual_features", {}).get("mode") != "clip_rn50_layer1":
        raise ValueError("This diagnostic requires the frozen CLIP policy")
    if not policy.encoder.history_enabled:
        raise ValueError("This diagnostic requires a policy with the historical encoder")
    stride, action_stride = cfg["data"].get("observation_stride", 1), cfg["model"].get("action_stride", 1)
    if stride != action_stride:
        raise ValueError("This diagnostic assumes one retained observation per predicted target")
    frames, raw_indices = load_frames(args, cfg)
    block_size = cfg["model"]["block_size"]
    block = frames[:block_size]
    timings = {}
    options = dict(device=device, warmup=args.warmup, repeats=args.repeats)

    def record(name, function):
        timings[name] = measure(function, **options)
        print(json.dumps({"event": "perception_timing", "component": name,
                          **timings[name]}), flush=True)

    def memory():
        return StreamingMemory(policy.encoder, block_size, archive_device="cpu")

    def complete_update():
        stream = memory()
        block_id, leaves = stream._encode(block, "execution", True)
        stream._archive.add_block(leaves, block_id)
        return stream

    def pending_update():
        stream = memory()
        _, leaves = stream._encode(block[:-1], "execution", False)
        stream._archive.set_pending("execution", leaves)
        return stream

    def streaming_window():
        stream = memory()
        stream.reset(current=frames[0])
        for frame in frames[1:args.execute_targets + 1]:
            stream.observe(frame)
        archive = stream.archive
        current = policy.encoder.current(stream.current)
        return stream, archive, current

    record("current_encoder_cached_descriptor", lambda: policy.encoder.current(frames[-1]))
    record("complete_block_encoder_cached_descriptors",
           lambda: policy.encoder.encode_frames(block, "execution", completed=True))
    record("complete_block_encode_transfer_cpu_hierarchy", complete_update)
    if block_size > 1:
        record("pending_prefix_encode_transfer_cpu_hierarchy", pending_update)
    record("retained_observation_window_update_and_current", streaming_window)

    if not args.skip_raw:
        cfg["model"]["visual_features"]["checkpoint"] = str(args.clip.resolve())
        extractor = FrozenCLIPFeatures(cfg, device=device)
        geometry = cfg.get("geometry", {})
        adapter = RoboMMEAdapter(
            "VideoUnmask", split="train", env=object(), points=cfg["model"]["points"],
            crop=geometry["crop"], voxel_size=geometry.get("voxel_size", 0.005),
            max_depth_m=geometry.get("max_depth", 4.0),
            point_sampling=point_sampler_settings(cfg), center_sampling=center_sampler_settings(cfg),
            center_counts=center_counts(cfg), feature_extractor=extractor,
            observation_stride=stride,
        )
        raw_observations = []
        with h5py.File(args.raw, "r") as handle:
            episode = handle[args.episode]
            adapter.calibration = {
                f"{camera}_camera_intrinsic": np.asarray(episode["setup"][f"{camera}_camera_intrinsic"])
                for camera in ("front", "wrist")
            }
            for index in raw_indices:
                observation = episode[f"timestep_{index}"]["obs"]
                raw_observations.append({field + "_list": [np.asarray(observation[field])]
                                         for field in OBSERVATION_FIELDS})
        iteration = 0

        def raw_preprocess():
            nonlocal iteration
            offset = iteration % len(raw_observations)
            adapter._clock["execution"] = frames[offset].source_index
            adapter._seen.clear()
            result = adapter.ingest(raw_observations[offset], {}, event_id=f"diagnostic/{iteration}")
            iteration += 1
            if len(result) != 1:
                raise ValueError("Expected one retained real observation")
            return result

        record("raw_rgbd_clip_centers_and_cpu_frame", raw_preprocess)

    estimate = None
    if not args.skip_raw:
        estimate = (
            args.execute_targets * timings["raw_rgbd_clip_centers_and_cpu_frame"]["mean_seconds"]
            + timings["retained_observation_window_update_and_current"]["mean_seconds"]
        )
    result = {
        "diagnostic": True, "synthetic": False, "task": "VideoUnmask", "episode": args.episode,
        "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": file_sha256(args.checkpoint),
        "checkpoint_step": int(state["step"]), "source": source_revision(),
        "hardware": {"device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                     "torch": torch.__version__, "threads": args.threads},
        "protocol": {"encoder_precision": "fp32", "clip_precision": "fp32_no_tf32",
                     "archive_device": "cpu", "raw_cameras": ["front", "wrist"],
                     "warmup": args.warmup, "repeats": args.repeats,
                     "native_nominal_hz": 20, "observation_stride": stride,
                     "action_stride": action_stride, "execute_targets": args.execute_targets,
                     "block_frames": block_size, "partial_frames": block_size - 1,
                     "current_tokens": cfg["model"]["current_tokens"],
                     "history_tokens_per_full_block": cfg["model"]["visual_tokens"],
                     "source_indices": [frame.source_index for frame in frames], "raw_indices": raw_indices},
        "timings": timings, "estimated_shared_seconds_per_replan": estimate,
        "limitations": [
            "Bounded repeated real training frames; not a new closed-loop success evaluation.",
            "HDF5 reads, model/CLIP loading, reset conditioning video, and simulator rendering/physics are excluded.",
            "The estimated shared cost adds per-frame raw preprocessing to the measured cached streaming window; it is not one end-to-end rollout measurement.",
            "Streaming window starts at an empty execution archive; later binary-counter merges and archive scanning need separate long-history measurements.",
            "No action decoding, selected-token transfer/read adapter, or router costs are included here.",
            "Source indices are recorded-frame clocks; 20 Hz is the nominal native cadence, not verified continuity of the released demonstration.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(result, args.output)
    print(json.dumps({"output": str(args.output.resolve()),
                      "estimated_shared_seconds_per_replan": estimate}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, default=Path("data/inspection/VideoUnmask.h5"))
    parser.add_argument("--features", type=Path, default=Path("data/inspection/features"))
    parser.add_argument("--alignment", type=Path, default=Path("data/alignment.json"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw/record_dataset_VideoUnmask.h5"))
    parser.add_argument("--clip", type=Path, default=Path("cache/backbones/clip_RN50.pt"))
    parser.add_argument("--episode", default="episode_0")
    parser.add_argument("--start-source-index", type=int, default=0)
    parser.add_argument("--execute-targets", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--skip-raw", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.repeats <= 100 or not 0 <= args.warmup <= 20:
        parser.error("Require 1–100 repeats and 0–20 warmup iterations")
    if not 1 <= args.execute_targets <= 32 or args.start_source_index < 0 or args.threads < 1:
        parser.error("Require 1–32 executed targets, nonnegative source index and positive thread count")
    run(args)


if __name__ == "__main__":
    main()
