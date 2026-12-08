"""Synthetic lifecycle diagnostics; subprocesses stand in for fitting/closed-loop rollouts."""

import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import pytest
import torch
import wandb

from stmem.config import load_config, source_revision
from stmem.evaluation import student_router_sweep as sweep
from stmem.evaluation.selection import random_packet_settings
from stmem.evaluation.workload import planned_episodes
from stmem.training.checkpoints import atomic_json, file_sha256
from stmem.training.periodic_router_fit import fit_protocol


def student(run_dir, step):
    cfg = load_config("configs/base.yaml")
    cfg["training"].update(context_mix={"tree": 1}, periodic_rollouts={"execute_actions": 8})
    cfg["data"]["synthetic"] = False
    cfg["tracking"].update(mode="offline", enabled=True, name="test-sweep")
    path = run_dir / f"step_{step:08d}.pt"
    torch.save({"config": cfg, "step": step, "stage": "compact"}, path)
    return path


def simulate(output, snapshot, cfg, step, router=None):
    hashes = {str(snapshot): file_sha256(snapshot)}
    protocol = fit_protocol(cfg)
    episodes = cfg["evaluation"]["validation_episode_total"]
    cfg["model"]["execute"] = 8
    if router:
        hashes[str(router)] = file_sha256(router)
        options = dict(protocol=protocol, controller="packet", selection="learned")
    else:
        options = random_packet_settings(cfg, protocol["reader"], cfg["model"]["budget"], 8)
    cfg["evaluation"]["utility_routing"] = options
    manifest = output / "manifest.json"
    atomic_json(
        {
            "config": cfg,
            "checkpoints": hashes,
            "source": source_revision(),
            "policy_checkpoint_step": step,
            "policy_checkpoint_sha256": hashes[str(snapshot)],
            "planned": planned_episodes(cfg),
            "split": "val",
            "method": "TREE",
            "budget": protocol["budget"],
            "selection_family": None,
            "intervention": "none",
        },
        manifest,
    )
    atomic_json({"status": "complete", "manifest_sha256": file_sha256(manifest)}, output / "complete.json")
    # Later snapshots have higher synthetic macroscopic success for testing promotion.
    atomic_json(
        {
            "status": "complete",
            "macro_success": 0.2 * (step // 10000),
            "overall": {
                "planned": episodes,
                "recorded": episodes,
                "complete": True,
                "errors": 0,
                "timeouts": 2,
                "successes": 4,
                "success_rate": 4 / episodes,
            },
        },
        output / "summary.json",
    )


def test_sorted_sweep_resume_backfill_and_matched_training_reuse(tmp_path, monkeypatch):
    run_dir = tmp_path / "compact"
    run_dir.mkdir()
    second, first = student(run_dir, 20000), student(run_dir, 10000)
    (run_dir / "last.pt").write_bytes(b"ignored rolling checkpoint")
    calls = []
    failed = False
    sdk = Mock(step=0, dir=str(tmp_path / "wandb/files"), summary={})
    init = Mock(return_value=sdk)
    monkeypatch.setattr(wandb, "init", init)
    monkeypatch.delenv("WANDB_MODE", raising=False)

    def fake(module, args, log):
        nonlocal failed
        options = dict(zip(args[::2], args[1::2]))
        snapshot = options["--checkpoint"]
        step = torch.load(snapshot, weights_only=False)["step"]
        cfg = json.loads(options["--config"].read_text())
        assert cfg["tracking"]["enabled"] is False
        out = options["--output"]
        if module.endswith("periodic_router_fit"):
            calls.append((step, "fit"))
            out.mkdir()
            hashes = {}
            for k in (5000, 10000):
                f = out / f"step_{k:08d}.pt"
                f.write_text(f"fixture {step}-{k}")
                hashes[str(k)] = file_sha256(f)
            sha = file_sha256(snapshot)
            atomic_json(
                {
                    "status": "complete",
                    "student_sha256": sha,
                    "router_sha256": hashes,
                    "identity": {
                        "student_sha256": sha,
                        "protocol": fit_protocol(cfg),
                        "student_step": step,
                        "source_sha256": source_revision()["source_sha256"],
                    },
                    "labels": {"candidate_labels": 16000},
                },
                out / "fit.json",
            )
        else:
            assert options["--num-gpus"] == 4 and options["--workers-per-gpu"] == 4 and "--resume" in args
            assert cfg["evaluation"]["validation_episode_total"] == 200
            calls.append((step, out.name))
            if step == 20000 and out.name == "router_10k" and not failed:
                failed = True
                raise RuntimeError("interrupted simulator fixture")
            simulate(out, snapshot, cfg, step, options.get("--router-checkpoint"))

    monkeypatch.setattr(sweep, "run_module", fake)
    # First checkpoint has an already completed matched random training-time sweep.
    online = run_dir / "rollouts/random_packet" / first.stem
    simulate(online / "evaluation", first, sweep.checkpoint_config(first, 10000, 200), 10000)
    atomic_json({"status": "complete"}, online / "result.json")
    with pytest.raises(RuntimeError, match="interrupted simulator"):
        sweep.sweep(run_dir)
    root = sweep.sweep(run_dir)
    assert calls == [
        (10000, "fit"),
        (10000, "router_5k"),
        (10000, "router_10k"),
        (20000, "fit"),
        (20000, "router_5k"),
        (20000, "router_10k"),
        (20000, "router_10k"),
    ]
    for variant in ("router_5k", "router_10k"):
        best = sweep.read(root / f"best_{variant}.json")
        assert best["step"] == 20000 and (root / best["student_path"]).samefile(second)
        assert file_sha256(root / best["router_path"]) == best["router_sha256"]
    assert not list(root.glob("step_*/routers/*.pt"))
    assert not list((root / first.stem).glob("best_*/*.pt"))
    sweep.sweep(run_dir, include_random=True)
    assert calls[-1] == (20000, "random_packet") and len(calls) == 8
    sweep.sweep(run_dir, include_random=True)
    assert len(calls) == 8
    assert len({c.kwargs["id"] for c in init.call_args_list}) == 1
    history = [v.args[0] for v in sdk.log.call_args_list]
    assert len(history) == 6 and {x["rollout/checkpoint_step"] for x in history} == {10000, 20000}
    for arm in ("random_packet", "router_5k", "router_10k"):
        assert sum(f"rollout/{arm}_success_rate" in x for x in history) == 2
    student(run_dir, 30000)
    sweep.sweep(run_dir)
    assert calls[-3:] == [(30000, "fit"), (30000, "router_5k"), (30000, "router_10k")]


def test_incompatible_training_result_never_enters_learning_curve(tmp_path):
    checkpoint = student(tmp_path, 20000)
    cfg = sweep.checkpoint_config(checkpoint, 20000, 200)
    online = tmp_path / "rollouts/random_packet" / checkpoint.stem
    # A hypothetical older screen used a different episode step cap at this same checkpoint.
    reduced = sweep.checkpoint_config(checkpoint, 20000, 200)
    reduced["evaluation"]["max_steps"] = 500
    simulate(online / "evaluation", checkpoint, reduced, 20000)
    atomic_json({"status": "complete"}, online / "result.json")
    assert (
        sweep.random_outcome(
            tmp_path,
            Path("offline") / checkpoint.stem,
            checkpoint,
            cfg,
            20000,
            file_sha256(checkpoint),
            False,
            4,
            4,
            source_revision()["source_sha256"],
        )
        is None
    )


def test_attached_cli_executes_real_checkpoint_discovery(tmp_path):
    entrypoint = Path(__file__).resolve().parents[1] / "scripts/evaluate_student_routers.py"
    atomic_json({"job_type": "compact", "project": "fixture", "entity": "fixture", "id": "fixture"},
                tmp_path / "tracking.json")
    # An empty synthetic run must reach the coordinator and fail before any GPU or W&B work.
    result = subprocess.run(
        [sys.executable, entrypoint, "--run-dir", tmp_path, "--include-random", "--log-to-training-run"],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode != 0
    assert f"No numbered student checkpoints in {tmp_path}" in result.stderr


def test_attached_sweep_appends_each_result_once_to_original_training_run(tmp_path, monkeypatch):
    import importlib.util

    entrypoint = Path(__file__).resolve().parents[1] / 'scripts/evaluate_student_routers.py'
    spec = importlib.util.spec_from_file_location('evaluate_student_routers', entrypoint)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.setattr(script, 'source_revision', lambda: {'source_sha256': 'fixture-source'})
    run_dir = tmp_path / 'compact'
    run_dir.mkdir()
    root = run_dir / 'router_sweep'
    training = {'id': 'student-id', 'entity': None, 'name': 'a2a_07', 'job_type': 'compact',
                'project': 'chronotree', 'url': 'https://wandb.ai/original/chronotree/runs/student-id'}
    atomic_json(training, run_dir / 'tracking.json')
    monkeypatch.setenv('WANDB_PROJECT', 'chronotree-routers')
    sdk = Mock()
    init = Mock(return_value=sdk)
    monkeypatch.setattr(wandb, 'init', init)

    def generate(variant, step):
        panel = root / f'step_{step:08}'
        atomic_json({'step': step, 'manifest_sha256': variant, 'success_rate': .25, 'macro_success': .3,
                     'episodes': 200, 'timeouts': 41, 'variant': variant}, panel / f'{variant}_result.json')

    def first(command, *, env):
        assert env['WANDB_MODE'] == 'disabled'
        assert '--include-random' in command and '--log-to-training-run' not in command
        atomic_json({'run_dir': str(run_dir), 'planned': list(range(200)),
                     'source_sha256': 'fixture-source'}, root / 'protocol.json')
        generate('random_packet', 10000)
        proc = Mock(returncode=1)
        proc.poll.side_effect = [None, None, 1, 1]
        def wait(*, timeout):
            if not sdk.log.called:
                raise subprocess.TimeoutExpired(command, timeout)
            generate('router_5k', 10000)
        proc.wait.side_effect = wait
        return proc

    monkeypatch.setattr(script.subprocess, 'Popen', first)
    args = ['--run-dir', str(run_dir), '--log-to-training-run', '--include-random']
    with pytest.raises(subprocess.CalledProcessError):
        script.main(args)
    assert len(sdk.log.call_args_list) == 2
    assert init.call_args.kwargs['resume'] == 'must'
    assert init.call_args.kwargs['project'] == 'chronotree' and init.call_args.kwargs['entity'] == 'original'
    assert init.call_args.kwargs['id'] == 'student-id' and 'config' not in init.call_args.kwargs
    assert sdk.finish.call_args.kwargs == {'exit_code': 0}
    generate('router_10k', 10000)
    monkeypatch.setattr(script.subprocess, 'Popen', lambda *_args, **_kwargs: Mock(poll=lambda: 0, returncode=0))
    sdk.finish.side_effect = RuntimeError('W&B sync interrupted')
    with pytest.raises(RuntimeError, match='W&B sync interrupted'):
        script.main(args)
    assert len(sweep.read(root / 'training_wandb.json')['published']) == 2
    sdk.finish.side_effect = None
    script.main(args)
    sessions = init.call_count
    script.main(args)
    assert init.call_count == sessions
    assert len(sdk.log.call_args_list) == 4
    for variant, call in zip(script.VARIANTS, sdk.log.call_args_list[:3], strict=True):
        metrics, = call.args
        assert not call.kwargs and metrics['router_eval/checkpoint_step'] == 10000
        assert metrics[f'router_eval/{variant}_timeout_rate'] == 41 / 200
        assert metrics[f'router_eval/{variant}_success_rate'] == .25
    # A transient W&B outage must never terminate a live closed-loop evaluation.
    generate('random_packet', 20000)
    proc = Mock(returncode=0)
    proc.poll.side_effect = [None, None, 0, 0]
    proc.wait.side_effect = [subprocess.TimeoutExpired('sweep', 15), 0]
    monkeypatch.setattr(script.subprocess, 'Popen', lambda *_args, **_kwargs: proc)
    init.side_effect = [OSError('temporary outage'), sdk]
    script.main(args)
    proc.terminate.assert_not_called()
    assert len(sweep.read(root / 'training_wandb.json')['published']) == 4
    assert sweep.read(run_dir / 'tracking.json') == training
    # The coordinator may have failed before it could validate an existing output tree.
    protocol = sweep.read(root / 'protocol.json')
    atomic_json(dict(protocol, source_sha256='different-source'), root / 'protocol.json')
    monkeypatch.setattr(script.subprocess, 'Popen', lambda *_args, **_kwargs: Mock(poll=lambda: 1, returncode=1))
    with pytest.raises(ValueError, match='different training directory, episode panel or source'):
        script.main(args)
    atomic_json(dict(training, status='running'), run_dir / 'tracking.json')
    with pytest.raises(ValueError, match='still appears active'):
        script.main(args)
