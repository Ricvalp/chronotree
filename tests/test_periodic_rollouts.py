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
    cfg = {"stage": "compact", "seed": 0, "training": {"context_mix": {"tree": 1.0},
                                                        "periodic_rollouts": {"enabled": True}},
           "model": {"horizon": 16, "flow_steps": 8, "budget": 128}, "evaluation": {"seed": 1701},
           "labels": {"seed": 2026, "split_fraction": 0.8},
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
                 "policy_checkpoint_sha256": file_sha256(panel / "checkpoint.pt"),
                 "config": {"evaluation": {"utility_routing": runner.settings, "seed": 1701},
                            "model": {"execute": 8}}, "planned": runner.planned,
                 "method": "TREE", "budget": 128, "split": "val"}, manifest)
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
    assert (sidecar.root / "best_rollout.pt").read_text() == original
    assert read_json(sidecar.root / "best_rollout.json")["step"] == 2000
    metrics = sidecar.tracker.log.call_args
    assert metrics.args[0]["rollout/random_packet_macro_success"] == 0.14
    assert metrics.args[0]["rollout/checkpoint_step"] == 2000
    assert metrics.kwargs["step"] == 4100
    snapshot(sidecar, 4000)
    assert sidecar.pending is None
    snapshot(sidecar, 6000)
    complete(sidecar, 27)
    sidecar.finish(6500)
    assert read_json(sidecar.root / "best_rollout.json")["step"] == 2000
    snapshot(sidecar, 8000)
    complete(sidecar, 45, errors=1)
    sidecar.finish(9000)
    assert read_json(sidecar.root / "best_rollout.json")["step"] == 2000
    assert read_json(sidecar.root / "step_00008000/result.json")["status"] == "failed"
    snapshot(sidecar, 10000)
    complete(sidecar, 36)
    sidecar.finish(10500)
    assert read_json(sidecar.root / "best_rollout.json")["step"] == 10000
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
    assert read_json(sidecar.root / "best_rollout.json")["step"] == 2000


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
    assert "--router-checkpoint" not in command and "--selection-family" not in command
    assert command[command.index("--packet-selection") + 1] == "random"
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


def test_router_panel_reports_completed_episodes_during_long_simulations(sidecar, monkeypatch):
    cfg = sidecar.cfg
    cfg["training"]["periodic_rollouts"]["router_evaluation"] = True
    runner = PeriodicRollouts(cfg, sidecar.directory, Mock(), family="tree")
    runner._spawn = sidecar._spawn
    clock = Mock(return_value=100.0)
    monkeypatch.setattr("stmem.training.periodic_rollouts.time.monotonic", clock)
    snapshot(runner, 2000)
    runner.tracker.log.reset_mock()
    summary = runner._output() / "summary.json"
    atomic_json({"overall": {"completed": 12, "planned": 200, "recorded": 13, "errors": 1}}, summary)
    runner.poll(2110)
    runner.tracker.log.assert_called_once_with({
        "rollout_progress/checkpoint_step": 2000, "rollout_progress/phase": "random_packet",
        "rollout_progress/episodes_completed": 12, "rollout_progress/episodes_planned": 200,
        "rollout_progress/random_packet_percent": 6.0,
    }, step=2110)
    atomic_json({"overall": {"completed": 18, "planned": 200}}, summary)
    runner.poll(2500)  # Many optimizer updates can occur between filesystem reads.
    clock.return_value += 61
    runner.poll(2550)
    assert runner.tracker.log.call_args.args[0]["rollout_progress/random_packet_percent"] == 9.0
    clock.return_value += 61
    runner.poll(2700)
    assert runner.tracker.log.call_count == 2  # Unchanged count.
    summary.write_text("{")
    clock.return_value += 61
    runner.poll(2900)
    assert runner.tracker.log.call_count == 2  # A partial report cannot fail the trainer.
    complete(runner, successes=40)
    runner.poll(3100)
    assert runner.tracker.log.call_args_list[-2].args[0]["rollout_progress/random_packet_percent"] == 100
    assert runner.tracker.log.call_args.args[0]["rollout/random_packet_success_rate"] == .2
    assert runner.pending is None


def test_legacy_router_settings_and_pending_never_launch_fitting(sidecar):
    cfg = sidecar.cfg
    cfg["training"]["periodic_rollouts"].update(router_evaluation=True, router_fit_labels=16000)
    legacy = sidecar.directory / "router_rollouts/labels_16000/pending.json"
    atomic_json({"step": 8000, "phase": "fit"}, legacy)
    runner = PeriodicRollouts(cfg, sidecar.directory, Mock(), family="tree")
    runner._spawn = sidecar._spawn
    assert runner.pending is None
    with runner._lease() as lease:
        assert lease
        snapshot(runner, 10000)
        assert not runner._spawn.called
    snapshot(runner, 12000)
    assert runner.pending == 12000 and "stmem.evaluation.parallel" in runner._command()
    assert "--router-checkpoint" not in runner._command()
    complete(runner)
    runner.poll(12001)
    assert runner.pending is None and read_json(legacy) == {"step": 8000, "phase": "fit"}
