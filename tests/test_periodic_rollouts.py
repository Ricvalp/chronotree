"""CPU-only synthetic diagnostics for the training sidecar; no simulated task outcomes are measured."""

from collections import Counter
import os
from pathlib import Path
from unittest.mock import Mock

import pytest

from stmem.evaluation.metrics import TASKS
from stmem.evaluation.workload import planned_episodes
from stmem.training.checkpoints import atomic_json, file_sha256
from stmem.training.periodic_rollouts import PeriodicRollouts, read_json


@pytest.fixture
def sidecar(tmp_path, monkeypatch):
    cfg = {"stage": "compact", "training": {"periodic_rollouts": {"enabled": True}},
           "model": {"horizon": 16, "budget": 128}, "evaluation": {"seed": 1701},
           "data": {"tasks": list(TASKS)}}
    runner = PeriodicRollouts(cfg, tmp_path, Mock(), family="tree")
    runner._spawn = Mock(side_effect=lambda lease: Mock(pid=42, poll=Mock(return_value=None)))
    monkeypatch.delenv("STMEM_STOP_FILE", raising=False)
    return runner


def snapshot(runner, step):
    path = runner.directory / "last.pt"
    fresh = runner.directory / "next.pt"
    fresh.write_text(f"synthetic-checkpoint-{step}")
    fresh.replace(path)
    runner.maybe_start(step, path)
    return path


def complete(runner, successes=28, *, errors=0):
    panel = runner._panel()
    output = panel / "evaluation"
    manifest = output / "manifest.json"
    atomic_json({"policy_checkpoint_step": runner.pending,
                 "policy_checkpoint_sha256": file_sha256(panel / "checkpoint.pt")}, manifest)
    atomic_json({"status": "complete", "manifest_sha256": file_sha256(manifest)}, output / "complete.json")
    atomic_json({"status": "complete", "macro_success": successes / runner.episodes,
                 "overall": {"complete": True, "recorded": runner.episodes, "planned": runner.episodes,
                             "errors": errors, "timeouts": 0, "successes": successes,
                             "success_rate": successes / runner.episodes}}, output / "summary.json")
    runner.process.poll.return_value = 0


def test_identical_fixed_panel_is_exactly_200_across_all_tasks(sidecar):
    cases = planned_episodes(sidecar.cfg)
    assert len(set(cases)) == len(cases) == 200
    sizes = Counter(task for task, _ in cases)
    assert list(sizes.values()) == [13] * 8 + [12] * 8
    for task in TASKS:
        assert [idx for name, idx in cases if name == task] == list(range(sizes[task]))
    sidecar.cfg["evaluation"]["split"] = "test"
    with pytest.raises(ValueError, match="validation-only"):
        planned_episodes(sidecar.cfg)


def test_periodic_skip_snapshot_identity_and_best_selection(sidecar):
    snapshot(sidecar, 1999)
    assert sidecar.pending is None
    snapshot(sidecar, 2000)
    original = (sidecar._panel() / "checkpoint.pt").read_text()
    snapshot(sidecar, 4000)
    assert sidecar.pending == 2000 and sidecar._spawn.call_count == 1
    assert (sidecar._panel() / "checkpoint.pt").read_text() == original
    skipped = read_json(sidecar.root / "step_00004000/result.json")
    assert skipped["status"] == "skipped_busy"
    complete(sidecar)
    sidecar.poll(4100)
    assert (sidecar.directory / "best_rollout.pt").read_text() == original
    assert read_json(sidecar.directory / "best_rollout.json")["step"] == 2000
    metrics = sidecar.tracker.log.call_args
    assert metrics.args[0]["rollout/macro_success"] == 0.14
    assert metrics.args[0]["rollout/checkpoint_step"] == 2000
    assert metrics.kwargs["step"] == 4100
    snapshot(sidecar, 4000)
    assert sidecar.pending is None
    snapshot(sidecar, 6000)
    complete(sidecar, 27)
    sidecar.finish(6500)
    assert read_json(sidecar.directory / "best_rollout.json")["step"] == 2000
    snapshot(sidecar, 8000)
    complete(sidecar, 45, errors=1)
    sidecar.finish(9000)
    assert read_json(sidecar.directory / "best_rollout.json")["step"] == 2000
    assert read_json(sidecar.root / "step_00008000/result.json")["status"] == "failed"
    snapshot(sidecar, 10000)
    complete(sidecar, 36)
    sidecar.finish(10500)
    assert read_json(sidecar.directory / "best_rollout.json")["step"] == 10000
    assert not list(sidecar.root.glob("step_*/checkpoint.pt"))


def test_restart_recovers_only_snapshot_and_respects_external_lease(sidecar):
    snapshot(sidecar, 2000)
    sidecar.close()
    sidecar.process.terminate.assert_called_once()
    resumed = PeriodicRollouts(sidecar.cfg, sidecar.directory, Mock(), family="tree")
    assert resumed.pending == 2000
    resumed._spawn = sidecar._spawn
    with sidecar._lease() as original_lease:
        assert original_lease
        resumed.poll(2200)
        assert resumed.process is None
    resumed.next_external_check = 0
    resumed.poll(2210)
    assert resumed.process is not None
    complete(resumed)
    # Simulate parent death immediately after child durably completed, before poll().
    recovering = PeriodicRollouts(sidecar.cfg, sidecar.directory, Mock(), family="tree")
    recovering._spawn = Mock(side_effect=AssertionError("Must reuse the receipt"))
    recovering.poll(2211)
    assert recovering.pending is None
    assert read_json(sidecar.directory / "best_rollout.json")["step"] == 2000


def test_launch_isolated_to_one_of_the_training_gpus(sidecar, monkeypatch):
    from stmem.evaluation import devices

    device = {"uuid": "GPU-12345678-0000-0000-0000-000000000001", "pci_bus_id": "0000:01:00.0"}
    monkeypatch.setattr(devices, "discover_devices", lambda n: [device])
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,4")
    popen = Mock(return_value=Mock(pid=42))
    monkeypatch.setattr("stmem.training.periodic_rollouts.subprocess.Popen", popen)
    del sidecar._spawn
    snapshot(sidecar, 2000)
    args, kwargs = popen.call_args
    command = args[0]
    assert command[command.index("--selection-family") + 1] == "tree"
    assert command[command.index("--method") + 1] == "TREE"
    assert command[command.index("--episode-count") + 1] == "13"
    assert command[command.index("--num-gpus") + 1] == "1"
    assert command[command.index("--execute-actions") + 1] == "8"
    assert Path(command[command.index("--checkpoint") + 1]).name == "checkpoint.pt"
    env = kwargs["env"]
    assert env["CUDA_VISIBLE_DEVICES"] == device["uuid"] and env["WANDB_MODE"] == "disabled"
    assert "WORLD_SIZE" not in env and "RANK" not in env
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "3,4"


def test_warning_during_final_drain_retains_snapshot_for_next_allocation(sidecar, monkeypatch):
    import subprocess

    stop = sidecar.directory / "slurm.stop"
    monkeypatch.setenv("STMEM_STOP_FILE", str(stop))
    snapshot(sidecar, 2000)

    def simulate_allocation_warning(timeout):
        assert timeout <= 5
        stop.touch()
        raise subprocess.TimeoutExpired(cmd="evaluation", timeout=timeout)

    sidecar.process.wait.side_effect = simulate_allocation_warning
    assert sidecar.finish(2000) is False
    assert read_json(sidecar.pending_path)["step"] == 2000
    assert (sidecar._panel() / "checkpoint.pt").is_file()
