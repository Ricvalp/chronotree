"""CPU-only synthetic diagnostics for the training sidecar; no simulated task outcomes are measured."""

from collections import Counter
import os
from pathlib import Path
from unittest.mock import Mock

import pytest

from stmem.evaluation.metrics import TASKS
from stmem.evaluation.workload import planned_episodes
from stmem.training.checkpoints import atomic_json, file_sha256
from stmem.training.periodic_rollouts import PeriodicRollouts, read_json, router_rollout_root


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


def fitted(runner):
    directory = runner._panel() / "routers"
    directory.mkdir()
    hashes = {}
    for step in (5000, 10000):
        router = directory / f"step_{step:08d}.pt"
        router.write_text(f"synthetic-router-{runner.pending}-{step}")
        hashes[str(step)] = file_sha256(router)
    atomic_json({"status": "complete", "student_sha256": file_sha256(runner._panel() / "checkpoint.pt"),
                 "router_sha256": hashes,
                 "labels": {"candidate_labels": runner.fit_labels or 3847},
                 "identity": {"protocol": read_json(runner.root / "protocol.json")["router_fit"]}},
                directory / "fit.json")
    runner.process.poll.return_value = 0


def completed_packet_eval(runner, successes):
    panel = runner._panel()
    output = runner._output()
    manifest = output / "manifest.json"
    atomic_json({"policy_checkpoint_step": runner.pending,
                 "policy_checkpoint_sha256": file_sha256(panel / "checkpoint.pt"),
                 "config": {"model": {"execute": 8}, "evaluation": {"seed": 1701, "utility_routing": {
                     "controller": "packet", "selection": "random" if runner.phase == "random_packet" else "learned"}}},
                 "method": "TREE", "budget": 128, "planned": runner.planned, "split": "val",
                 "checkpoints": {str(runner._router()): file_sha256(runner._router())}}, manifest)
    atomic_json({"status": "complete", "manifest_sha256": file_sha256(manifest)}, output / "complete.json")
    atomic_json({"status": "complete", "macro_success": successes / runner.episodes,
                 "overall": {"complete": True, "recorded": runner.episodes, "planned": runner.episodes,
                             "errors": 0, "timeouts": 0, "successes": successes,
                             "success_rate": successes / runner.episodes}}, output / "summary.json")
    runner.process.poll.return_value = 0


@pytest.mark.parametrize("target", [None, 16000])
def test_serial_matched_router_panels_resume_and_retain_only_winning_pairs(sidecar, target):
    cfg = sidecar.cfg
    cfg["training"]["periodic_rollouts"]["router_evaluation"] = True
    if target is not None:
        cfg["training"]["periodic_rollouts"]["router_fit_labels"] = target
    runner = PeriodicRollouts(cfg, sidecar.directory, Mock(), family="tree")
    runner._spawn = sidecar._spawn
    for step, outcomes in [(2000, (25, 30, 40)), (6000, (28, 35, 38))]:
        snapshot(runner, step)
        assert runner.phase == "fit"
        assert "stmem.training.periodic_router_fit" in runner._command()
        fitted(runner)
        runner.poll(step + 1)
        assert runner.tracker.log.call_args.args[0]["rollout/fit_candidate_labels"] == (target or 3847)
        if step == 2000:
            # Training advanced to another due step during validation; never queue it.
            snapshot(runner, 4000)
            assert read_json(runner.root / "step_00004000/result.json")["status"] == "skipped_busy"
        for phase, successes in zip(("random_packet", "router_5k", "router_10k"), outcomes, strict=True):
            assert runner.phase == phase
            runner.poll(step + 2)
            command = runner._command()
            assert command[command.index("--packet-selection") + 1] == ("random" if phase == "random_packet" else "learned")
            assert command[command.index("--num-gpus") + 1] == "1"
            assert command[command.index("--checkpoint") + 1] == str(runner._panel() / "checkpoint.pt")
            assert command[command.index("--router-checkpoint") + 1] == str(runner._router())
            completed_packet_eval(runner, successes)
            if phase == "router_5k":
                # A restart after the child finishes must consume its durable manifest.
                runner = PeriodicRollouts(cfg, runner.directory, runner.tracker, family="tree")
                runner._spawn = sidecar._spawn
            runner.poll(step + 3)
            row = runner.tracker.log.call_args.args[0]
            assert row["rollout/checkpoint_step"] == step
            assert row[f"rollout/{phase}_success_rate"] == successes / 200
            assert row.get("rollout/fit_labels_requested") == target
        assert runner.pending is None
        result = read_json(runner.root / f"step_{step:08d}/result.json")
        assert result["status"] == "complete" and result.get("fit_labels_requested") == target
    best_directory = sidecar.directory if target is None else router_rollout_root(sidecar.directory, target)
    for endpoint, best in (("5k", 6000), ("10k", 2000)):
        result = read_json(best_directory / f"best_router_{endpoint}.json")
        assert result["step"] == best
        assert file_sha256(best_directory / result["student_path"]) == result["checkpoint_sha256"]
        assert file_sha256(best_directory / result["router_path"]) == result["router_sha256"]
    assert (best_directory / "best_random_packet.pt").is_file()
    assert len(list(runner.root.rglob("router.pt"))) == 2
    assert not list(runner.root.glob("step_*/routers/*.pt"))
    assert not list(runner.root.glob("step_*/checkpoint.pt"))


def test_new_label_budget_preserves_previous_pending_panel_and_bests_and_shares_lease(sidecar):
    cfg = sidecar.cfg
    options = cfg["training"]["periodic_rollouts"]
    options.update(router_evaluation=True, router_fit_states=256)
    old = PeriodicRollouts(cfg, sidecar.directory, Mock(), family="tree")
    old._spawn = sidecar._spawn
    snapshot(old, 2000)
    legacy_best = old.directory / "best_random_packet.pt"
    legacy_best.write_bytes(b"synthetic-best")
    legacy_receipt = old.directory / "best_random_packet.json"
    atomic_json({"macro_success": 0.9, "step": 1000}, legacy_receipt)
    del options["router_fit_states"]
    options["router_fit_labels"] = 16000
    runner = PeriodicRollouts(cfg, sidecar.directory, Mock(), family="tree")
    runner._spawn = Mock(side_effect=sidecar._spawn)
    assert runner.root == old.root / "labels_16000" and runner.pending is None
    with old._lease() as lease:
        assert lease
        snapshot(runner, 4000)
        assert read_json(runner.root / "step_00004000/result.json")["reason"] == "external_evaluator"
        runner._spawn.assert_not_called()
    snapshot(runner, 6000)
    assert runner.pending == 6000
    fitted(runner)
    runner.poll(6001)
    runner.poll(6002)
    completed_packet_eval(runner, 10)
    runner.poll(6003)
    assert read_json(runner.root / "best_random_packet.json")["step"] == 6000
    assert read_json(old.pending_path)["step"] == 2000
    assert legacy_best.read_bytes() == b"synthetic-best" and read_json(legacy_receipt)["step"] == 1000


def test_wrong_label_count_aborts_before_simulation(sidecar):
    cfg = sidecar.cfg
    cfg["training"]["periodic_rollouts"].update(router_evaluation=True, router_fit_labels=16000)
    runner = PeriodicRollouts(cfg, sidecar.directory, sidecar.tracker, family="tree")
    runner._spawn = sidecar._spawn
    snapshot(runner, 2000)
    fitted(runner)
    fit_path = runner._panel() / "routers/fit.json"
    fit = read_json(fit_path)
    fit["labels"]["candidate_labels"] -= 1
    atomic_json(fit, fit_path)
    runner.poll(2001)
    result = read_json(runner.root / "step_00002000/result.json")
    assert result["status"] == "failed" and list(result["phases"]) == ["fit"]
    assert "16000" in result["phases"]["fit"]["error"] and runner.pending is None


def test_interrupted_fit_relaunches_for_same_frozen_student(sidecar, monkeypatch):
    cfg = sidecar.cfg
    cfg["training"]["periodic_rollouts"]["router_evaluation"] = True
    runner = PeriodicRollouts(cfg, sidecar.directory, Mock(), family="tree")
    runner._spawn = sidecar._spawn
    snapshot(runner, 2000)
    # The walltime signal wrapper records the warning before the allocation is stopped.
    stop = runner.directory / "old-allocation.stop"
    stop.touch()
    monkeypatch.setenv("STMEM_STOP_FILE", str(stop))
    runner.process.poll.return_value = -15
    assert not runner.finish(2010)
    runner.close()
    assert read_json(runner.pending_path) == {"step": 2000, "phase": "fit"}
    sha = file_sha256(runner._panel() / "checkpoint.pt")
    monkeypatch.setenv("STMEM_STOP_FILE", str(runner.directory / "new-allocation.stop"))
    resume = PeriodicRollouts(cfg, sidecar.directory, Mock(), family="tree")
    resume._spawn = sidecar._spawn
    resume.poll(2011)
    assert resume.phase == "fit" and resume.process.pid == 42
    assert sha == file_sha256(resume._panel() / "checkpoint.pt")


def test_router_panel_reports_completed_episodes_during_long_simulations(sidecar, monkeypatch):
    cfg = sidecar.cfg
    cfg["training"]["periodic_rollouts"]["router_evaluation"] = True
    runner = PeriodicRollouts(cfg, sidecar.directory, Mock(), family="tree")
    runner._spawn = sidecar._spawn
    clock = Mock(return_value=100.0)
    monkeypatch.setattr("stmem.training.periodic_rollouts.time.monotonic", clock)
    snapshot(runner, 2000)
    fitted(runner)
    runner.poll(2100)
    runner.poll(2101)
    assert runner.phase == "random_packet"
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
    completed_packet_eval(runner, successes=40)
    runner.poll(3100)
    assert runner.tracker.log.call_args_list[-2].args[0]["rollout_progress/random_packet_percent"] == 100
    assert runner.tracker.log.call_args.args[0]["rollout/random_packet_success_rate"] == .2
    runner.poll(3200)
    atomic_json({"overall": {"completed": 18, "planned": 200}}, runner._output() / "summary.json")
    runner.poll(3201)
    assert runner.tracker.log.call_args.args[0]["rollout_progress/router_5k_percent"] == 9.0


@pytest.mark.parametrize("fail_fit", [False, True])
def test_one_off_evaluation_lifecycle_and_duplicate_launch(sidecar, monkeypatch, fail_fit):
    """Run the standalone entry point with a synthetic checkpoint, stub SDK and simulator."""
    import fcntl
    import runpy
    import torch
    import wandb

    step = 190000
    cfg = sidecar.cfg
    cfg["tracking"] = {"enabled": True, "mode": "offline"}
    checkpoint = sidecar.directory / "standalone.pt"
    torch.save({"config": cfg, "stage": "compact", "step": step}, checkpoint)
    evaluate = runpy.run_path(str(Path(__file__).parents[1] / "scripts/evaluate_student_routers.py"))["evaluate"]
    sdk = Mock(step=0, dir=str(sidecar.directory / "wandb/files"), summary={})
    init = Mock(return_value=sdk)
    monkeypatch.setattr(wandb, "init", init)
    monkeypatch.delenv("WANDB_MODE", raising=False)
    monkeypatch.setattr("stmem.training.periodic_rollouts.time.sleep", lambda _: None)
    root = sidecar.directory / "campaign" / f"step_{step:08d}_{file_sha256(checkpoint)[:16]}_labels16000"
    root.mkdir(parents=True)
    with (root / "launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            evaluate(checkpoint, root.parent)
    phases = []

    def synthetic_phase(runner, lease):
        assert lease
        phases.append(runner.phase)
        runner.process = Mock(pid=42)
        if runner.phase == "fit" and fail_fit:
            runner.process.poll.return_value = 1
        elif runner.phase == "fit":
            fitted(runner)
        else:
            completed_packet_eval(runner, 40)
        return runner.process

    monkeypatch.setattr(PeriodicRollouts, "_spawn", synthetic_phase)
    for _ in range(2):
        if fail_fit:
            with pytest.raises(RuntimeError, match="(incomplete|failed)"):
                evaluate(checkpoint, root.parent)
        else:
            assert evaluate(checkpoint, root.parent)["status"] == "complete"
    assert init.call_count == 1
    assert phases == (["fit"] if fail_fit else ["fit", "random_packet", "router_5k", "router_10k"])
    assert read_json(root / "tracking.json")["status"] == ("failed" if fail_fit else "completed")
    sdk.finish.assert_called_once_with(exit_code=int(fail_fit))
