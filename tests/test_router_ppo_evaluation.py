"""CPU synthetic checkpoints through production PPO deployment and HPC pinning."""

from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hpc.evaluate import prepare_router_checkpoint  # noqa: E402
from stmem.evaluation.utility_router import evaluation_settings, load_deployable_router  # noqa: E402
from stmem.memory.utility_routing import build_scorer, feature_spec  # noqa: E402
from stmem.training.checkpoints import file_sha256  # noqa: E402
from stmem.training.router_ppo_core import PPOActorCritic, make_ppo_checkpoint  # noqa: E402


@pytest.fixture(params=["TREE", "FLAT"])
def checkpoints(request, tmp_path):
    reader, width = request.param, 8
    protocol = {"budget": 128, "candidate_limit": 8, "packet_max_cost": 8,
                "execute_targets": 8, "flow_steps": 8, "key_width": 4}
    actor = build_scorer(width, 4)
    identity = {"student_sha256": "synthetic-student-sha", "teacher_sha256": "synthetic-teacher-sha",
                "reader": reader, "target": "packet", "feature_spec": feature_spec(width),
                "protocol": deepcopy(protocol)}
    original = {
        "schema": "utility_router_checkpoint_v1", "stage": "router", "step": 20000,
        "model": deepcopy(actor.state_dict()), "config": {"reader": reader.lower(), "model": {"width": width}},
        "reader": reader.lower(), "target": "packet", "target_scale": 1.,
        "identity": identity, "feature_schema": feature_spec(width),
        "protocol": deepcopy(protocol), "utility_protocol": deepcopy(protocol),
        "provenance": {"compact": identity["student_sha256"], "teacher": identity["teacher_sha256"],
                       "objective": "expert_full_h16_fm", "credit_target": "packet"},
    }
    source = tmp_path / "supervised.pt"
    torch.save(original, source)
    model = PPOActorCritic(actor)
    state = make_ppo_checkpoint(model, None, original, manifest_id="synthetic-ppo-manifest",
                                initial_router_sha256=file_sha256(source), step=3)
    ppo = tmp_path / "ppo_last.pt"
    torch.save(state, ppo)
    return {"reader": reader, "original": original, "source": source, "state": state,
            "ppo": ppo, "student_sha256": identity["student_sha256"], "protocol": protocol}


def test_dispatch_loads_frozen_ppo_actor_with_unchanged_observable_protocol(checkpoints):
    fixture = checkpoints
    actor, state = load_deployable_router(
        fixture["ppo"], device="cpu", expected_student_sha256=fixture["student_sha256"],
        expected_teacher_sha256="synthetic-teacher-sha", expected_reader=fixture["reader"],
    )
    original_actor, original = load_deployable_router(
        fixture["source"], device="cpu", expected_student_sha256=fixture["student_sha256"],
        expected_reader=fixture["reader"],
    )
    assert not actor.training and all(not parameter.requires_grad for parameter in actor.parameters())
    assert state["provenance"]["objective"] == "terminal_task_success"
    assert original["provenance"]["objective"] == "expert_full_h16_fm"
    assert state["provenance"]["compact"] == original["provenance"]["compact"]
    assert state["utility_protocol"] == original["utility_protocol"] == fixture["protocol"]
    assert state["initialization"]["router_sha256"] == file_sha256(fixture["source"])
    assert state["step_semantics"] == "ppo_update_rounds" and state["step"] == 3
    for key in actor.state_dict():
        torch.testing.assert_close(actor.state_dict()[key], original_actor.state_dict()[key], rtol=0, atol=0)
    settings = evaluation_settings(state, budget=128)
    assert settings["protocol"] == fixture["protocol"]
    assert settings["selection"] == "learned" and settings["controller"] == "packet"
    assert settings["scope"] == "development_only"
    assert settings["training_objective"] == "terminal_task_success"
    assert settings["comparison"] == "ppo_task_success"
    assert settings["ppo_manifest_id"] == "synthetic-ppo-manifest"
    random_settings = evaluation_settings(state, selection="random", budget=128)
    assert random_settings["protocol"] == settings["protocol"]
    assert random_settings["selection"] == "random"
    with pytest.raises(ValueError, match="budget"):
        evaluation_settings(state, budget=64)


def test_dispatch_rejects_mismatched_policy_reader_and_reward_provenance(checkpoints, tmp_path):
    fixture = checkpoints
    with pytest.raises(ValueError, match="student_sha256"):
        load_deployable_router(fixture["ppo"], expected_student_sha256="another-student")
    other_reader = "FLAT" if fixture["reader"] == "TREE" else "TREE"
    with pytest.raises(ValueError, match="reader"):
        load_deployable_router(fixture["ppo"], expected_reader=other_reader)
    corrupt = tmp_path / "corrupt.pt"
    for field, value in (("training_split", "val"), ("objective", "expert_full_h16_fm"),
                         ("reward", "oracle_shaping"), ("discount", .99)):
        state = deepcopy(fixture["state"])
        state["provenance"][field] = value
        torch.save(state, corrupt)
        with pytest.raises(ValueError, match="objective/split/reward"):
            load_deployable_router(corrupt)
    changed = deepcopy(fixture["state"])
    changed["utility_protocol"]["candidate_limit"] = 16
    torch.save(changed, corrupt)
    with pytest.raises(ValueError, match="protocol"):
        load_deployable_router(corrupt)


def test_hpc_snapshot_pins_ppo_actor_and_resumes_original_version(checkpoints, tmp_path):
    fixture = checkpoints
    snapshot = tmp_path / "evaluation/router.pt"
    state, sha = prepare_router_checkpoint(fixture["ppo"], snapshot, None,
                                            fixture["student_sha256"], fixture["reader"])
    assert sha == file_sha256(fixture["ppo"]) == file_sha256(snapshot)
    assert state["schema"] == "utility_router_ppo_checkpoint_v1"
    receipt = json.loads(snapshot.with_suffix(".json").read_text())
    assert receipt == {"source_checkpoint": str(fixture["ppo"]), "sha256": sha, "step": 3}
    # A running PPO training job may replace last.pt. This queued evaluation
    # still deploys its previously pinned actor and the same compact policy.
    next_state = deepcopy(fixture["state"])
    next_state["step"] = 4
    torch.save(next_state, fixture["ppo"])
    previous = {"source_router_checkpoint": str(fixture["ppo"]), "router_checkpoint_sha256": sha}
    resumed, same_sha = prepare_router_checkpoint(fixture["ppo"], snapshot, previous,
                                                  fixture["student_sha256"], fixture["reader"])
    assert resumed["step"] == 3 and same_sha == sha
    _, deployed = load_deployable_router(snapshot, expected_student_sha256=fixture["student_sha256"],
                                         expected_reader=fixture["reader"])
    assert deployed["step"] == 3
    assert evaluation_settings(deployed, budget=128)["protocol"] == fixture["protocol"]
    # A snapshot modified after submission cannot masquerade as the same run.
    torch.save(next_state, snapshot)
    with pytest.raises(ValueError, match="snapshot is missing or changed"):
        prepare_router_checkpoint(fixture["ppo"], snapshot, previous,
                                  fixture["student_sha256"], fixture["reader"])


def test_hpc_rejects_wrong_student_or_reader_before_rendering(checkpoints, tmp_path):
    fixture = checkpoints
    with pytest.raises(ValueError, match="different compact"):
        prepare_router_checkpoint(fixture["ppo"], tmp_path / "wrong_student.pt", None,
                                  "wrong-student", fixture["reader"])
    other_reader = "FLAT" if fixture["reader"] == "TREE" else "TREE"
    with pytest.raises(ValueError, match="reader"):
        prepare_router_checkpoint(fixture["ppo"], tmp_path / "wrong_reader.pt", None,
                                  fixture["student_sha256"], other_reader)


def test_real_evaluation_cli_dispatches_ppo_checkpoint_and_records_distinct_objective(
        checkpoints, tmp_path, monkeypatch):
    """Real model/checkpoint/CLI path; only simulator and telemetry are fakes."""
    from stmem import evaluate
    from stmem.config import load_config
    from stmem.evaluation.runner import OnlinePolicy
    from stmem.models.policy import MemoryPolicy
    from test_tracking_evaluation import FakeTracker

    fixture = checkpoints
    cfg = load_config("configs/debug/teacher.yaml")
    cfg["stage"] = "compact"
    cfg["model"].update(width=8, heads=2, layers=1, text_layers=1, points=8,
                        horizon=16, execute=4, flow_steps=8, budget=128)
    cfg["data"]["tasks"] = ["VideoUnmask"]
    cfg["evaluation"].update(episode_count=1, video_cap=0)
    cfg["training"]["precision"] = "fp32"
    policy = MemoryPolicy(cfg)
    student = tmp_path / "compact.pt"
    torch.save({"config": cfg, "model": policy.state_dict(), "stage": "compact", "step": 95000}, student)
    original = deepcopy(fixture["original"])
    original["identity"]["student_sha256"] = file_sha256(student)
    original["provenance"]["compact"] = file_sha256(student)
    model = PPOActorCritic(build_scorer(8, 4))
    model.actor.load_state_dict(original["model"])
    state = make_ppo_checkpoint(model, None, original, manifest_id="synthetic-ppo-manifest",
                                initial_router_sha256=file_sha256(fixture["source"]), step=3)
    torch.save(state, fixture["ppo"])
    config = tmp_path / "policy_config.json"
    config.write_text(json.dumps(cfg))
    output = tmp_path / "cli_evaluation"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(evaluate, "RunTracker", FakeTracker)
    monkeypatch.setattr(evaluate, "environment_manifest", lambda: {"scope": "synthetic CPU diagnostic"})
    monkeypatch.setattr(evaluate, "source_revision", lambda: {"source_sha256": "synthetic-source"})
    monkeypatch.setattr(evaluate, "RoboMMEAdapter", lambda *a, **k: SimpleNamespace(close=lambda: None))
    seen = []

    def episode(adapter, online, **kwargs):
        assert isinstance(online, OnlinePolicy)
        assert online.utility_router is not None and online.scorer is None
        assert online.method == fixture["reader"]
        assert online.cfg["model"]["execute"] == 8 and online.cfg["model"]["flow_steps"] == 8
        assert online.cfg["evaluation"]["utility_routing"]["training_objective"] == "terminal_task_success"
        assert not online.utility_router.router.training
        assert all(not parameter.requires_grad for parameter in online.utility_router.router.parameters())
        seen.append(kwargs["episode_idx"])
        return {"task": "VideoUnmask", "episode_idx": 0, "status": "success", "actions": []}

    monkeypatch.setattr(evaluate, "run_episode", episode)
    monkeypatch.setattr(sys, "argv", ["stmem.evaluate", "--config", str(config),
                                     "--checkpoint", str(student), "--router-checkpoint", str(fixture["ppo"]),
                                     "--method", fixture["reader"], "--output", str(output)])
    evaluate.main()
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["config"]["evaluation"]["utility_routing"]["comparison"] == "ppo_task_success"
    assert manifest["config"]["model"]["execute"] == 8
    assert manifest["checkpoints"][str(fixture["ppo"].resolve())] == file_sha256(fixture["ppo"])
    assert json.loads((output / "summary.json").read_text())["overall"]["successes"] == 1
    evaluate.main()
    assert seen == [0]  # resume reuses the saved outcome with the same identity
