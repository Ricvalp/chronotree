"""Small synthetic CPU and Slurm-render diagnostics for the specialist campaign."""

import importlib.util
import json
from pathlib import Path
import subprocess

import torch
import yaml

from stmem.training.runtime import load_checkpoint
from test_compact_hpc import launcher  # noqa: F401
from test_frozen_feature_cache import cache_input, prepare  # noqa: F401
from test_training_continuation import cpu_training  # noqa: F401


spec = importlib.util.spec_from_file_location("reader_students", Path(__file__).resolve().parents[1] / "hpc/reader_students.py")
reader_students = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader_students)

def test_four_independent_allocations_and_scratch_only_retry(launcher, monkeypatch):  # noqa: F811
    monkeypatch.setattr(reader_students, "inspect_hierarchy", lambda *_: None)
    args = ["--site", str(launcher.site), "--cache-name", "memory_fv_seed0", "--name", "cpu_fixture"]
    reader_students.main(args)
    for arm in reader_students.ARMS:
        generated = launcher.repo / "hpc/generated" / f"cpu_fixture_{arm}"
        plan = json.loads((generated / "plan.json").read_text())
        reader_students.ready_plan(plan["startup_plan"])
        script = Path(plan["script"])
        subprocess.run(["bash", "-n", script], check=True)
        assert "#SBATCH --time=72:00:00" in script.read_text()
        assert "#SBATCH --gres=gpu:b200:2" in script.read_text()
        assert "--nproc-per-node=2" in script.read_text()
        assert "--exclusive" not in script.read_text()
        cfg = yaml.safe_load(Path(plan["config"]).read_text())
        training = cfg["training"]
        assert training["context_mix"] == {"flat" if arm == "flat_random" else "tree": 1.0}
        assert training["effective_batch"] == launcher.cfg["training"]["effective_batch"] * (
            2 if arm == "tree_scratch" else 1)
        assert training["tree_refinement_candidates"] == (4 if arm == "tree_effect" else 1)
        assert cfg["model"]["budgets"] == [128]
        assert cfg["model"]["visual_features"] == launcher.cfg["model"]["visual_features"]
        assert cfg["model"]["visual_features"]["mode"] == "clip_rn50_layer1"
        assert training["steps"] == training["schedule_steps"] == 200_000
        assert training["checkpoint_steps"] == list(range(10_000, 200_001, 10_000))
        assert training["periodic_rollouts"]["episodes"] == 200 and training["periodic_rollouts"]["every_steps"] == 2000
        assert bool(plan["teacher"]) == (arm != "tree_scratch")
        if arm == "tree_scratch":
            assert "teacher" not in cfg["checkpoints"]
            assert "hierarchy_cache_root" not in training
        assert not (generated / "submitted.json").exists()
    launcher.teacher.unlink()  # Scratch-only render needs no learned weights.
    reader_students.main([*args, "--arms", "tree_scratch", "--resume"])


def test_best_loss_tracks_optimizer_updates_across_resume(cpu_training, cache_input, tmp_path):  # noqa: F811
    # Synthetic pixel descriptors in the real on-disk CLIP sidecar format.
    cfg, _, _, _ = cache_input
    prepare(cache_input)
    cfg["paths"]["run_root"] = str(tmp_path)
    cfg["tracking"].update(enabled=False, scenes={"enabled": False})
    cfg["stage"] = "compact"
    cfg["training"].update(student_initialization="scratch", save_best_loss=True,
                           context_mix={"tree": 1.0}, intermediate_probability=0,
                           steps=3, effective_batch=2, microbatch=2, workers=0,
                           checkpoint_every=10000, checkpoint_steps=[2])
    cfg["model"].update(proprioception_mode="none", condition_on_previous_commands=False,
                        width=16, heads=4, layers=1, text_layers=1)
    directory = tmp_path / "seed0/compact"
    stop = tmp_path / "synthetic.stop"
    stop.touch()
    assert cpu_training.train_policy(cfg, "compact", stop_file=stop, attention_every=0) == 75
    projection = "encoder.visual.feature_projection.1.weight"
    first_projection = load_checkpoint(directory / "last.pt")["model"][projection]
    stop.unlink()
    assert cpu_training.train_policy(cfg, "compact", resume=directory / "last.pt", attention_every=0) == 0
    metrics = [json.loads(row) for row in (directory / "metrics.jsonl").read_text().splitlines()]
    expected = min(metrics, key=lambda row: row["training_action_loss"])
    last = load_checkpoint(directory / "last.pt")
    best = load_checkpoint(directory / "best_loss.pt")
    assert best["step"] == expected["step"] and last["step"] == 3
    assert last["best_training_loss"] == {"step": expected["step"], "loss": expected["training_action_loss"]}
    assert (directory / "step_00000002.pt").is_file()
    assert last["provenance"]["dependencies"] == {}
    assert not torch.equal(first_projection, last["model"][projection])
    assert all(torch.isfinite(t).all() for t in best["model"].values())
