"""CPU-only synthetic receipts test the launch and reporting paths, not GPU speed."""
import json
import os
from pathlib import Path
import sys

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hpc import reader_students  # noqa: E402
from scripts import benchmark_live_training as pilot  # noqa: E402
from stmem.config import dependency, load_config, run_dir
from test_compact_hpc import launcher  # noqa: F401


@pytest.fixture
def prepared(launcher, tmp_path):  # noqa: F811
    reader_students.main(["--site", str(launcher.site), "--cache-name", "memory_fv_seed0", "--arms", "a2a_03"])
    source = launcher.repo / "hpc/generated/a2a_03/config.yaml"
    cfg = load_config(source)
    original_directory = run_dir(cfg)
    original_directory.mkdir(parents=True)
    original_checkpoint = original_directory / "last.pt"
    original_checkpoint.write_text("existing training state")
    # A teacher path expressed relative to the original run root has to be resolved before relocation.
    cfg["checkpoints"]["teacher"] = "{run_root}/" + os.path.relpath(launcher.teacher, cfg["paths"]["run_root"])
    source.write_text(yaml.safe_dump(cfg))
    original_source = source.read_bytes()
    root = tmp_path / "pilot run"
    pilot.prepare(source, root, steps=4)
    assert source.read_bytes() == original_source and original_checkpoint.read_text() == "existing training state"
    return cfg, root, source


def test_isolated_pilot_preserves_training_recipe(prepared, launcher):  # noqa: F811
    original, root, source = prepared
    for mode in ("shared", "staged"):
        cfg = load_config(root / f"{mode}.yaml")
        for key in ("seed", "data", "geometry", "model", "profile"):
            assert cfg[key] == original[key]
        assert run_dir(cfg) == root / mode / "seed0/compact"
        assert dependency(cfg, "compact").parent == run_dir(cfg)
        assert dependency(cfg, "teacher").resolve() == launcher.teacher
        t = cfg["training"]
        assert t["steps"] == 4 and t["schedule_steps"] == original["training"]["schedule_steps"] == 200000
        for key in ("lr", "warmup_steps", "effective_batch", "microbatch", "workers", "encoder_block_batch_size",
                    "student_initialization", "context_mix", "prefetch_factor", "tree_refinement_candidates"):
            assert t[key] == original["training"][key]
        assert not t["periodic_rollouts"]["enabled"] and not t["save_best_loss"]
        assert not cfg["tracking"]["enabled"]
    with pytest.raises((FileExistsError, ValueError)):
        pilot.prepare(source, root, steps=4)


def test_paired_end_to_end_and_staging_break_even(prepared):
    from stmem.config import digest, source_revision
    from stmem.training.checkpoints import file_sha256

    original, root, _ = prepared
    scratch = str(root / "scratch")
    staging = {"status": "ready", "path": scratch, "elapsed_seconds": 19,
               "copied_bytes": 100000, "reused_bytes": 0}
    (root / "staging.json").write_text(json.dumps(staging))
    for mode, seconds, wait in (("shared", [24, 16, 8, 12], 5), ("staged", [14, 10, 4, 4], 1)):
        cfg = load_config(root / f"{mode}.yaml")
        run = run_dir(cfg)
        run.mkdir(parents=True)
        provenance = {"data": "synthetic timing test", "model": digest(cfg["model"]),
                      "training": digest(cfg["training"]), "dependencies": {"teacher": file_sha256(dependency(cfg, "teacher"))},
                      "seed": cfg["seed"], "world_size": 2, "effective_batch": 128,
                      "training_engine": "padded_policy_batch_v1", "sampler": "task_balanced_shuffle_v2",
                      "rank_assignment": "rotating_rank_v1"}
        (run / "manifest.json").write_text(json.dumps({
            "source": source_revision(), "provenance": provenance, "precision": "bf16",
            "feature_io": {"active": True, "cache_root_override": scratch if mode == "staged" else None},
        }))
        (run / "complete.json").write_text(json.dumps({"status": "complete", "completed_steps": 4, "intended_steps": 4}))
        rows = [dict(step=i, step_seconds_max_rank=s, feature_wait_seconds_max_rank=wait,
                     feature_bytes_rank=500 * i, feature_transfer_bytes_rank=512 * i,
                     history_leaves_per_update_rank=2 * i, examples=i * 128, effective_batch=128,
                     training_action_loss=0.1 * i, learning_rate=i * 1e-6)
                for i, s in enumerate(seconds, 1)]
        metrics = run / "metrics.jsonl"
        metrics.write_text("".join(json.dumps(row) + "\n" for row in rows))
        (root / f"{mode}_wall_seconds.txt").write_text(str(sum(seconds) + 10))
    result = pilot.report(root)
    assert result["cases"]["shared"]["windows"]["first_two"]["mean_step_seconds"] == 20
    assert result["cases"]["shared"]["windows"]["subsequent"]["mean_step_seconds"] == 10
    assert result["cases"]["staged"]["windows"]["subsequent"]["examples_per_second"] == original["training"]["effective_batch"] / 4
    assert result["comparison"]["subsequent_speedup"] == 2.5
    assert result["comparison"]["break_even_updates"] == 4
    # Readers that consume different data cannot establish a matched training speedup.
    rows[-1]["feature_bytes_rank"] += 1
    metrics.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError):
        pilot.report(root)
