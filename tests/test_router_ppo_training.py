"""Synthetic CPU integration: complete-episode credit and exact round resume."""
from copy import deepcopy
import json

import pytest
import torch

from stmem.training import router_ppo as training
from stmem.training import router_ppo_core as core
from stmem.training import router_ppo_manifest as manifests
from stmem.training import utility_routers as supervised
from stmem.training.router_ppo_collect import CollectionInterrupted, validate_episode
from stmem.training.runtime import load_checkpoint
from stmem.training.checkpoints import file_sha256
from test_tracking_routers import RecordingTracker
from test_utility_router_fit import setup_fit as _setup_fit


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    _setup_fit.__wrapped__(tmp_path, monkeypatch)
    supervised.train("synthetic-study", tmp_path / "supervised", reader="TREE", target="packet", device="cpu")
    initial = tmp_path / "supervised/last.pt"
    monkeypatch.setattr(training, "RunTracker", RecordingTracker)
    options = manifests.options_with_defaults({"updates": 2, "episodes_per_update": 4,
                                              "num_gpus": 1, "workers_per_gpu": 1,
                                              "epochs": 2, "batch": 4, "target_kl": .1})
    return {"experiment_id": "synthetic_ppo_rounds", "source": {"source_sha256": "synthetic"},
            "configuration": {"seed": 1, "paths": {}, "data": {"tasks": ["TaskA", "TaskB"]},
                              "tracking": {"enabled": True, "mode": "offline"}},
            "options": options,
            "dependencies": {"initial_router": {"path": str(initial), "sha256": file_sha256(initial)},
                             "student": {"sha256": "student-hash"}},
            "training_pool": [{"task": task, "episode_id": f"episode_{episode}", "episode_idx": episode}
                              for task in ("TaskA", "TaskB") for episode in range(4)]}


def fake_pool(manifest, interrupt=False):
    class Pool:
        closed = False
        def __init__(self, path, output):
            self.output = output
        def collect(self, update, checkpoint, **kwargs):
            if interrupt and update == 2:
                raise CollectionInterrupted()
            state = load_checkpoint(checkpoint)
            model, _ = core.initialize_actor_critic(manifest["dependencies"]["initial_router"]["path"],
                                                     "student-hash", "TREE")
            model.actor.load_state_dict(state["model"])
            model.critic.load_state_dict(state["critic"])
            output = []
            for episode in manifests.episode_roster(manifest, update):
                rng = torch.Generator().manual_seed(episode["seed"])
                reward = float(episode["slot"] % 2)
                rows = []
                for count in (1, 3, 2):
                    query = torch.randn(model.query_dim, generator=rng)
                    candidates = torch.randn(count, model.candidate_dim, generator=rng)
                    with torch.no_grad():
                        dist, value = model.distribution(query[None], candidates[None],
                                                         torch.ones(1, count, dtype=torch.bool))
                        action = int(torch.multinomial(dist.probs[0], 1, generator=rng).item())
                        logp = float(dist.log_prob(torch.tensor([action])).item())
                    rows.append({"query": query, "candidates": candidates, "action": action,
                                 "old_logp": logp, "old_value": float(value.item()), "return": reward})
                payload = {"episode": episode, "manifest_id": manifest["experiment_id"],
                           "actor_sha256": file_sha256(checkpoint), "transitions": rows,
                           "result": {"task": episode["task"], "episode_idx": episode["episode_idx"],
                                      "split": "train", "noise_seed": episode["seed"],
                                      "valid_training_rollout": True,
                                      "status": "success" if reward else "fail", "primitive_commands": 8}}
                path = training.transition_path(self.output, update, episode["slot"])
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(payload, path)
                output.append(payload)
            return output
        def close(self):
            Pool.closed = True
    return Pool


def run_cpu(manifest, output, *, interrupted=False, resume=False):
    output.mkdir()
    return training._train_locked(output / "manifest.json", output, manifest, resume=resume,
                                  stop_file=None, device="cpu", pool_factory=fake_pool(manifest, interrupted))


def test_ppo_complete_round_resume_matches_uninterrupted(experiment, tmp_path):
    direct, resumed = tmp_path / "direct", tmp_path / "resumed"
    result = run_cpu(experiment, direct)
    assert result["status"] == "complete" and result["updates_completed"] == 2
    partial = run_cpu(experiment, resumed, interrupted=True)
    assert partial["status"] == "checkpointed_partial" and partial["updates_completed"] == 1
    assert not (resumed / "complete.json").exists()
    result = training._train_locked(resumed / "manifest.json", resumed, experiment, resume=True,
                                   stop_file=None, device="cpu", pool_factory=fake_pool(experiment))
    assert result["status"] == "complete"
    first, second = load_checkpoint(direct / "last.pt"), load_checkpoint(resumed / "last.pt")
    for component in ("model", "critic"):
        for key in first[component]:
            torch.testing.assert_close(first[component][key], second[component][key], atol=0, rtol=0)
    assert first["totals"]["episodes"] == second["totals"]["episodes"] == 8
    assert first["totals"]["packet_actions"] == 24
    assert not list(resumed.glob("rollouts/**/*.pt"))  # outcomes remain; features bounded
    assert (resumed / "update_00000000.pt").is_file() and (resumed / "update_00000002.pt").is_file()
    assert not (resumed / "partial.json").exists()
    metrics = [json.loads(row) for row in (resumed / "metrics.jsonl").read_text().splitlines()]
    assert [row["ppo/update"] for row in metrics] == [1, 2]
    assert all(row["rollout/success_rate"] == .5 for row in metrics)
    actor, checkpoint = core.load_ppo_router(resumed / "last.pt", expected_student_sha256="student-hash")
    assert checkpoint["step"] == 2 and not actor.training


def test_episode_roster_is_task_balanced_fixed_and_uses_only_training_pool(experiment):
    rounds = [manifests.episode_roster(experiment, index) for index in (1, 2)]
    assert rounds == [manifests.episode_roster(experiment, index) for index in (1, 2)]
    for task in ("TaskA", "TaskB"):
        chosen = [row for rows in rounds for row in rows if row["task"] == task]
        assert len({row["episode_idx"] for row in chosen}) == 4
    assert all(row["split"] == "train" for rows in rounds for row in rows)
    assert len({row["seed"] for rows in rounds for row in rows}) == 8
    with pytest.raises(ValueError):
        manifests.episode_roster(experiment, 3)


def test_saved_episode_rejects_stale_actor_outcome_corruption_and_infrastructure(experiment):
    episode = manifests.episode_roster(experiment, 1)[0]
    payload = {"manifest_id": experiment["experiment_id"], "actor_sha256": "old", "episode": episode,
               "result": {"task": episode["task"], "episode_idx": episode["episode_idx"], "split": "train",
                          "noise_seed": episode["seed"], "status": "fail", "valid_training_rollout": True},
               "transitions": [{"return": 0.}]}
    kwargs = {"manifest_id": experiment["experiment_id"], "actor_sha256": "old", "episode": episode}
    assert validate_episode(payload, **kwargs) is payload
    with pytest.raises(ValueError, match="different scene"):
        validate_episode(payload, **{**kwargs, "actor_sha256": "new"})
    altered = deepcopy(payload)
    altered["transitions"][0]["return"] = 1.
    with pytest.raises(ValueError, match="terminal outcome"):
        validate_episode(altered, **kwargs)
    for status in ("error", "infrastructure_error", "policy_error"):
        altered = deepcopy(payload)
        altered["result"]["status"] = status
        with pytest.raises(ValueError, match="Infrastructure"):
            validate_episode(altered, **kwargs)
    for fields in ({"valid_training_rollout": False}, {"error": "wall-clock limit"}, {"close_error": "device lost"}):
        altered = deepcopy(payload)
        altered["result"].update(fields)
        with pytest.raises(ValueError, match="Infrastructure"):
            validate_episode(altered, **kwargs)


def test_training_pool_rejects_reserved_episodes_and_changed_parent(tmp_path):
    parent = {"training_pool": [{"task": "TaskA", "episode_id": "episode_0"}],
              "diagnostic_episodes": [], "reserved_validation_episodes": [],
              "episode_partitions": [{"task": "TaskA", "episode_id": "episode_0", "partition": "train"}],
              "configuration": {"data": {"tasks": ["TaskA"]}}}
    path = tmp_path / "parent.json"
    path.write_text(json.dumps(parent))
    study = {"parent_manifest": str(path), "parent_manifest_sha256": file_sha256(path),
             "training_pool": deepcopy(parent["training_pool"])}
    assert manifests.training_pool(study)[0]["episode_idx"] == 0
    parent["reserved_validation_episodes"] = parent["training_pool"]
    path.write_text(json.dumps(parent))
    with pytest.raises(ValueError, match="parent manifest"):
        manifests.training_pool(study)
    study["parent_manifest_sha256"] = file_sha256(path)
    with pytest.raises(ValueError, match="excluded"):
        manifests.training_pool(study)
