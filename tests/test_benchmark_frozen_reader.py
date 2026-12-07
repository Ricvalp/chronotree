"""CPU-safe checks for the matched two-rank frozen-loader throughput diagnostic."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
import sys

import pytest
import torch

from stmem.models.batched_policy import TokenBank
from stmem.data.hierarchy_cache import build_hierarchy_cache
from stmem.data.packed_arrays import build_packed_arrays
from test_batched_training import _cpu_env, _write_config
from test_training_prefetch import frozen_prefetch_pipeline as frozen_pipeline_fixture

frozen_pipeline = frozen_pipeline_fixture

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("benchmark_frozen_reader", REPO / "scripts/benchmark_frozen_reader.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def test_summary_uses_slower_rank_per_update_and_wall_boundary():
    low = dict(wait=[0.1, 0.4], seconds=1.5, warmup_seconds=1, digest="first",
               sampled_peak_rss_bytes=50, sampled_peak_shm_bytes=999)
    high = dict(wait=[0.9, 0.2], seconds=2, warmup_seconds=3, digest="second",
                sampled_peak_rss_bytes=20, sampled_peak_shm_bytes=123)
    result = bench.summarize_case([low, high], 2, 128)
    assert result["examples_per_second"] == 128
    assert result["seconds_per_update"] == 1
    assert result["mean_rank_max_wait_seconds"] == pytest.approx((0.9 + 0.4) / 2)
    assert result["mean_wait_seconds_per_rank"] == pytest.approx([0.25, 0.55])
    assert result["sampled_peak_node_shm_used_bytes"] == 999
    assert result["final_batch_sha256_per_rank"] == ["first", "second"]


def test_digest_handles_empty_history_and_detects_changed_record():
    b = torch.tensor([1.0])
    bank = TokenBank(b, b, b.bool(), b)
    history = TokenBank(*(torch.empty(1, 0, 3) for _ in range(4)))
    batch = SimpleNamespace(positions=(2,), history_lengths=(0,), refinement_rows=None, refinement_counts=(),
                            current=bank, history=history, target_chunk=b, target_valid=b.bool(),
                            text=b, current_state=b, clocks=b, history_leaf_counts=b.long())
    before = bench.output_digest([batch])
    assert bench.output_digest([batch]) == before
    batch.target_chunk = b + 1
    assert bench.output_digest([batch]) != before


def test_sbatch_routes_to_active_checkout_and_preserves_args(tmp_path):
    srun = tmp_path / "srun"
    srun.write_text("#!/usr/bin/env python3\nimport sys, json\nprint(json.dumps(sys.argv[1:]))\n")
    srun.chmod(0o755)
    result = subprocess.run(
        ["bash", REPO / "hpc/jobs/benchmark_frozen_reader.sbatch", "--config", "my dir/a.yaml",
         "--packed-root", "packed", "--warmup", "8", "--steps", "12"],
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "STMEM_CODE_ROOT": str(REPO),
             "STMEM_PYTHON": "test-python", "SLURM_JOB_ID": "42", "SLURM_SUBMIT_DIR": str(tmp_path),
             "SLURM_CPUS_PER_TASK": "64"}, text=True, capture_output=True, check=True,
    )
    args = json.loads(result.stdout)
    assert "--nproc-per-node=2" in args
    assert "test-python" in args
    assert args[args.index("--output") + 1] == "runs/benchmarks/frozen_reader_42.json"
    assert args[args.index("--config") + 1] == "my dir/a.yaml"
    assert args[-6:] == ["--packed-root", "packed", "--warmup", "8", "--steps", "12"]

def test_two_rank_synthetic_cli_replays_both_backends(frozen_pipeline, tmp_path):
    cfg, _ = frozen_pipeline
    cache, = Path(cfg["paths"]["cache_root"]).glob("*/manifest.json")
    hierarchy = tmp_path / "hierarchy"
    packed = tmp_path / "packed"
    build_hierarchy_cache(cache.parent, output_root=hierarchy)
    build_packed_arrays(cache.parent, hierarchy, packed)
    student = {**cfg, "stage": "compact",
               "training": {**cfg["training"], "effective_batch": 8, "hierarchy_cache_root": str(hierarchy)}}
    out = tmp_path / "report.json"
    proc = subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
         str(REPO / "scripts/benchmark_frozen_reader.py"), "--config", str(_write_config(tmp_path / "cfg.yaml", student)),
         "--packed-root", str(packed), "--start-step", "3", "--workers", "1",
         "--warmup", "1", "--steps", "2", "--output", str(out)],
        env=_cpu_env(), text=True, capture_output=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(out.read_text())
    assert report["status"] == "complete" and report["synthetic_diagnostic"]
    a, b = report["cases"]
    assert a["backend"] == "hdf5" and b["backend"] == "packed"
    assert a["final_batch_sha256_per_rank"] == b["final_batch_sha256_per_rank"]
    assert len(set(b["final_batch_sha256_per_rank"])) == 2
    assert a["workers_per_rank"] == b["workers_per_rank"] == 1
