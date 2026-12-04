"""CPU-only synthetic PPO routing coverage, RNG and episode-reward checks."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from stmem.config import load_config
from stmem.data.dataset import synthetic_episode
from stmem.evaluation.robomme_adapter import ResetResult, StepResult
from stmem.memory.hierarchy import Archive
from stmem.memory.records import leaf_record
from stmem.memory.utility_routing import build_scorer, feature_spec
from stmem.models.policy import Evidence, MemoryPolicy
from stmem.training import router_ppo_rollout as rollout


class SyntheticActorCritic(nn.Module):
    def __init__(self, width=8):
        super().__init__()
        self.actor = build_scorer(width, 8)
        self.critic = nn.Linear(feature_spec(width)["query_dim"], 1)
        nn.init.zeros_(self.critic.weight)
        nn.init.zeros_(self.critic.bias)
        self.seen_autocast = []

    def distribution(self, query, candidates, mask, temperature=0.25):
        self.seen_autocast.append(torch.is_autocast_enabled(query.device.type))
        scores = self.actor(query[:, None], candidates) / temperature
        return torch.distributions.Categorical(logits=scores.masked_fill(~mask, -torch.inf)), self.critic(query)[:, 0]


def frozen_actor(width=8):
    return SyntheticActorCritic(width).eval().requires_grad_(False)


def protocol(budget=16, candidate_limit=8):
    return {"budget": budget, "candidate_limit": candidate_limit, "packet_max_cost": 8,
            "execute_targets": 1, "flow_steps": 2}


def evidence(width=8):
    archive = Archive()
    for source in ("conditioning", "execution"):
        records = [leaf_record(f"{source}-{i:03d}", torch.full((width,), i / 20),
                               torch.tensor([i / 20, i % 3, .2]), i / 20, source, "visual")
                   for i in range(24)]
        archive.add_block(records, source)
    current = [leaf_record("current", torch.ones(width), torch.zeros(3), 10., "execution", "visual")]
    return Evidence(archive, current, torch.ones(width), None, {"conditioning": 2., "execution": 10.})


@pytest.mark.parametrize("reader", ["TREE", "FLAT"])
def test_stochastic_route_keeps_exact_coverage_detached_rows_and_private_rng(reader):
    actor = frozen_actor()
    controller = rollout.StochasticPacketRouter(actor, reader=reader, budget=16, protocol=protocol())
    ev = evidence()
    before = torch.random.get_rng_state().clone()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        selected = controller.select(ev, seed=1907)
    assert torch.equal(before, torch.random.get_rng_state())
    assert actor.seen_autocast and not any(actor.seen_autocast)
    covered = [name for record in selected.records for name in record.leaf_ids]
    assert len(selected.records) == 16
    assert len(covered) == len(set(covered)) == 48
    assert set(covered) == {record.node_id for record in ev.archive.leaves}
    rows = controller.transitions
    assert len(rows) == selected.stats["utility_route_decisions"] > 0
    for row in rows:
        assert row["query"].dtype == row["candidates"].dtype == torch.float32
        assert row["query"].device.type == row["candidates"].device.type == "cpu"
        assert not row["query"].requires_grad and not row["candidates"].requires_grad
        assert row["replan_index"] == 0
        assert len(row["candidate_ids"]) == len(row["candidates"])
        assert 0 <= row["action"] < len(row["candidate_ids"])
        assert "return" not in row  # no outcome is available during routing
        distribution, values = actor.distribution(row["query"][None], row["candidates"][None],
                                                  torch.ones(1, len(row["candidates"]), dtype=torch.bool))
        assert row["old_logp"] == pytest.approx(distribution.log_prob(torch.tensor([row["action"]])).item())
        assert row["old_value"] == values.item()
    controller.reset()
    assert controller.transitions == [] and controller.replan_index == 0
    again = controller.select(ev, seed=1907)
    assert [row["action"] for row in rows] == [row["action"] for row in controller.transitions]
    assert [record.node_id for record in selected.records] == [record.node_id for record in again.records]
    assert all(parameter.grad is None for parameter in actor.parameters())


@pytest.mark.parametrize("reader", ["TREE", "FLAT"])
def test_singleton_decisions_are_kept_and_empty_histories_have_no_fake_transitions(reader):
    controller = rollout.StochasticPacketRouter(frozen_actor(), reader=reader, budget=16,
                                               protocol=protocol(candidate_limit=1))
    controller.select(evidence(), seed=3)
    assert controller.transitions
    assert all(row["singleton"] and row["action"] == 0 and row["old_logp"] == 0.
               for row in controller.transitions)
    controller.reset()
    empty = evidence()
    empty.archive.clear()
    assert controller.select(empty, seed=3).records == []
    assert controller.transitions == [] and controller.replan_index == 1
    empty.archive.add_block([leaf_record("past", torch.ones(8), torch.zeros(3), 1., "execution", "visual")])
    assert len(controller.select(empty, seed=3).records) == 1
    assert controller.transitions == []
    empty.clocks["execution"] = 1.
    with pytest.raises(ValueError, match="Current/future"):
        controller.select(empty, seed=3)


def test_router_rejects_mutable_actor_budget_mismatch_and_invalid_temperature():
    actor = SyntheticActorCritic()
    with pytest.raises(ValueError, match="frozen"):
        rollout.StochasticPacketRouter(actor, reader="TREE", budget=16, protocol=protocol())
    actor.eval().requires_grad_(False)
    with pytest.raises(ValueError, match="budget"):
        rollout.StochasticPacketRouter(actor, reader="TREE", budget=8, protocol=protocol())
    for value in (0., -1., float("nan"), float("inf")):
        with pytest.raises(ValueError, match="temperature"):
            rollout.StochasticPacketRouter(actor, reader="TREE", budget=16, protocol=protocol(), temperature=value)
    controller = rollout.StochasticPacketRouter(actor, reader="TREE", budget=16, protocol=protocol())
    actor.requires_grad_(True)
    with pytest.raises(ValueError, match="frozen"):
        controller.select(evidence(), seed=1)


@pytest.mark.parametrize("reader", ["TREE", "FLAT"])
def test_real_ppo_core_recomputes_behavior_probabilities_from_recorded_rows(reader):
    from stmem.training.router_ppo_core import PPOActorCritic, collate_transitions

    actor = PPOActorCritic(build_scorer(8, 8), hidden=8).eval().requires_grad_(False)
    controller = rollout.StochasticPacketRouter(actor, reader=reader, budget=16, protocol=protocol())
    controller.select(evidence(), seed=49)
    rows = [dict(row, **{"return": 1.}) for row in controller.transitions]
    batch = collate_transitions(rows)
    distribution, values = actor.distribution(batch["query"], batch["candidates"], batch["mask"])
    torch.testing.assert_close(distribution.log_prob(batch["actions"]), batch["old_logp"], atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(values, batch["old_values"], atol=0, rtol=0)


def episode_config():
    cfg = load_config("configs/debug/teacher.yaml")
    cfg["evaluation"].update(split="train", max_steps=10, timeout_seconds=30)
    cfg["training"]["precision"] = "fp32"
    cfg["model"].update(width=16, heads=4, layers=1, text_layers=1, points=8,
                        current_tokens=4, visual_tokens=4, horizon=4, execute=1,
                        flow_steps=2, action_stride=2, budget=16)
    cfg["data"].update(tasks=["VideoUnmask"], observation_stride=2)
    return cfg


def test_real_chunk_executor_preserves_sampling_and_assigns_terminal_success_only(monkeypatch):
    torch.set_num_threads(1)
    cfg = episode_config()
    policy = MemoryPolicy(cfg).eval().requires_grad_(False)
    actor = frozen_actor(16)
    episode = synthetic_episode(length=8, conditioning_length=5, points=8)
    commands, instances = [], []
    supplied_extractor = object()

    class FakeAdapter:
        def __init__(self, task, episode_idx, split, **kwargs):
            assert task == "VideoUnmask" and episode_idx == 2 and split == "train"
            assert kwargs["feature_extractor"] is supplied_extractor
            assert kwargs["observation_stride"] == 2 and kwargs["include_conditioning"]
            self.closed = False
            self.last_rgb = []
            self.last_preprocess_seconds = 0.
            instances.append(self)

        def reset(self):
            return ResetResult(episode.conditioning, episode.execution[0], episode.goal,
                               {"control_hz": 20, "effective_max_steps": 10})

        def step(self, action):
            commands.append(action.clone())
            terminal = len(commands) == 3
            return StepResult([] if terminal else [episode.execution[len(commands)]],
                              "success" if terminal else "ongoing", terminal, False,
                              command=action.cpu().numpy())

        def close(self):
            self.closed = True

    monkeypatch.setattr(rollout, "RoboMMEAdapter", FakeAdapter)
    original = deepcopy(policy.state_dict())
    value = rollout.run_training_episode(policy, cfg, actor, protocol(), "TREE", 16,
                                         "VideoUnmask", 2, 55, render_device=None,
                                         feature_extractor=supplied_extractor)
    result, rows = value["result"], value["transitions"]
    assert result["status"] == "success", result.get("error")
    assert result["valid_training_rollout"] and result["terminal_reward"] == 1.
    assert result["primitive_commands"] == 3 and len(result["decisions"]) == 2
    assert result["temporal_sampling"]["replan_primitive_steps"] == 2
    torch.testing.assert_close(commands[0], commands[1], rtol=0, atol=0)
    assert rows and {row["replan_index"] for row in rows} == {0, 1}
    assert all(row["return"] == 1. for row in rows)
    assert instances[0].closed
    for name, tensor in policy.state_dict().items():
        torch.testing.assert_close(tensor, original[name], rtol=0, atol=0)


@pytest.mark.parametrize("status,error,valid,reward", [
    ("fail", None, True, 0.), ("timeout", None, True, 0.),
    ("timeout", "Episode exceeded declared wall-clock timeout", False, None),
    ("error", "Vulkan device lost", False, None),
    ("policy_error", "invalid generated action", False, None),
])
def test_infrastructure_and_wall_timeouts_never_become_zero_reward_samples(monkeypatch, status, error, valid, reward):
    cfg = episode_config()
    policy = MemoryPolicy(cfg).eval().requires_grad_(False)
    actor = frozen_actor(16)
    monkeypatch.setattr(rollout, "RoboMMEAdapter", lambda *a, **k: SimpleNamespace(close=lambda: None))

    def fake_episode(adapter, online, **kwargs):
        assert kwargs["split"] == "train"
        online.utility_router.transitions.append({"synthetic_transition": True})
        return {"status": status, "error": error}

    monkeypatch.setattr(rollout, "run_episode", fake_episode)
    value = rollout.run_training_episode(policy, cfg, actor, protocol(), "TREE", 16,
                                         "VideoUnmask", 0, 10, render_device=None,
                                         feature_extractor=object())
    assert value["result"]["valid_training_rollout"] is valid
    assert value["result"]["terminal_reward"] == reward
    if valid:
        assert value["transitions"][0]["return"] == 0.
    else:
        assert value["transitions"] == []
        assert value["result"]["discarded_transition_count"] == 1
    if status == "timeout" and error:
        assert value["result"]["status"] == "infrastructure_error"
        assert value["result"]["wall_clock_timeout"]


def test_training_wrapper_rejects_validation_scenes_before_adapter_construction(monkeypatch):
    cfg = episode_config()
    cfg["evaluation"]["split"] = "val"
    monkeypatch.setattr(rollout, "RoboMMEAdapter", lambda *a, **k: pytest.fail("must not construct simulator"))
    with pytest.raises(ValueError, match="training split"):
        rollout.run_training_episode(None, cfg, None, protocol(), "TREE", 16, "VideoUnmask", 0, 1)
