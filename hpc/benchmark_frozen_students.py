#!/usr/bin/env python3
"""Prepare memory-mappable history columns and benchmark the two frozen student loaders."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import yaml

CODE = Path(__file__).resolve().parents[1]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from hpc.plan import positive_integer, read_site  # noqa: E402
from stmem.data.packed_arrays import (  # noqa: E402
    default_packed_root, estimate_packed_arrays, packed_array_status, validate_packed_arrays,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Print allocations without submitting (default)")
    mode.add_argument("--submit", action="store_true")
    mode.add_argument("--status", action="store_true", help="Inspect packed cache completion on disk")
    mode.add_argument("--estimate", action="store_true", help="Read source shapes and ID lengths for the packed disk estimate")
    parser.add_argument("--site", type=Path, default=CODE / "hpc/site_b200_4gpu.env")
    parser.add_argument("--packed-root", type=Path, help="Override the content-addressed default output directory")
    parser.add_argument("--arms", nargs="+", choices=("a2a_01", "a2a_02"), default=("a2a_01", "a2a_02"))
    parser.add_argument("--max-builders", type=positive_integer, default=4)
    parser.add_argument("--cpu-partition", help="Run cache preparation on this CPU partition without reserving GPUs")
    parser.add_argument("--warmup", type=positive_integer, default=64)
    parser.add_argument("--steps", type=positive_integer, default=1000)
    args = parser.parse_args(argv)
    site = read_site(args.site)
    repo = Path(site.get("STMEM_REPO_ROOT") or CODE).resolve()
    arms = list(dict.fromkeys(args.arms))
    configs = {arm: repo / "hpc/generated" / arm / "config.yaml" for arm in arms}
    try:
        hierarchies = {Path(yaml.safe_load(p.read_text())["training"]["hierarchy_cache_root"]).resolve()
                       for p in configs.values()}
        if len(hierarchies) != 1:
            parser.error("Selected students must use the same frozen hierarchy for a joint benchmark")
        hierarchy = hierarchies.pop()
        manifest = json.loads((hierarchy / "manifest.json").read_text())
        leaves = Path(manifest["identity"]["leaf_root"])
        packed = (repo / args.packed_root).resolve() if args.packed_root else default_packed_root(leaves, hierarchy)
        progress = packed_array_status(leaves, hierarchy, packed)
        print(f"Packed arrays: {packed}", flush=True)
        if args.status:
            print(json.dumps(progress, indent=2))
            return
        if args.estimate:
            print(json.dumps(estimate_packed_arrays(leaves, hierarchy), indent=2))
            return
        if args.submit:
            (repo / "hpc/logs").mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "STMEM_CODE_ROOT": str(CODE),
               "STMEM_PYTHON": site.get("STMEM_PYTHON") or str(repo / ".venv/bin/python")}
        options = ["sbatch", "--parsable"]
        for key in ("account", "qos", "constraint"):
            if value := site.get("STMEM_" + key.upper()):
                options.append(f"--{key}={value}")

        def submit(label, script, flags, arguments):
            command = [*options, *flags, str(CODE / "hpc/jobs" / script), *map(str, arguments)]
            print(shlex.join(command), flush=True)
            if not args.submit:
                return label + "_JOB"
            out = subprocess.check_output(command, cwd=repo, env=env, text=True)
            job = out.strip().split(";")[0]
            if not job.isdecimal():
                raise ValueError(f"Unexpected Slurm receipt for {label}: {out!r}")
            print(f"{label} submitted as {job}", flush=True)
            return job

        build = None
        if progress["status"] == "complete":
            validate_packed_arrays(leaves, hierarchy, packed)
        else:
            # If every shard published before the final worker was interrupted,
            # one existing shard job is enough to finish the root manifest.
            tasks = manifest["tasks"]
            indices = [i for i, task in enumerate(tasks) if task in progress["missing_tasks"]] or [0]
            array = (f"0-{len(tasks) - 1}" if len(indices) == len(tasks) and len(tasks) > 1
                     else ",".join(map(str, indices)))
            resources = ([f"--partition={args.cpu_partition}"] if args.cpu_partition
                         else ["--partition=aiq", "--gres=gpu:b200:1"])
            build = submit("build", "prepare_frozen_reader.sbatch",
                           [*resources, f"--array={array}%{min(len(indices), args.max_builders)}"],
                           ["--cache-root", leaves, "--hierarchy-root", hierarchy, "--output-root", packed])
        previous = None
        for arm, config in configs.items():
            # Serialize benchmarks to avoid making the two readers compete for I/O.
            # An unrelated failed benchmark still releases the next reader.
            dependencies = ([f"afterok:{build}"] if build else []) + ([f"afterany:{previous}"] if previous else [])
            flags = [f"--dependency={','.join(dependencies)}", "--kill-on-invalid-dep=yes"] if dependencies else []
            previous = submit(arm, "benchmark_frozen_reader.sbatch", flags,
                              ["--config", config, "--packed-root", packed,
                               "--warmup", args.warmup, "--steps", args.steps])
            if args.submit:
                print("Report:", repo / "runs/benchmarks" / f"frozen_reader_{previous}.json", flush=True)
    except (KeyError, ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
