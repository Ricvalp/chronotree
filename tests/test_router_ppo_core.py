"""Synthetic CPU PPO invariants; no simulator, reward tuning or real fitting."""
from copy import deepcopy
import math

import pytest
import torch

from stmem.memory.utility_routing import build_scorer, feature_spec
from stmem.training import router_ppo_core as core
from stmem.training import utility_routers as supervised
from test_utility_router_fit import setup_fit as _setup_fit


@pytest.fixture
def model():
    torch.manual_seed(19)
    return core.PPOActorCritic(build_scorer(8, 4))


def rollout_rows(model, counts=(3, 2, 1, 4)):
    rng = torch.Generator().manual_seed(7)
    rows = []
    for index, count in enumerate(counts):
        query = torch.randn(model.query_dim, generator=rng)
        candidates = torch.randn(count, model.candidate_dim, generator=rng)
        with torch.no_grad():
            distribution, value = model.distribution(
                query[None], candidates[None], torch.ones(1, count, dtype=torch.bool),
            )
            action = int(torch.multinomial(distribution.probs[0], 1, generator=rng).item())
            logp = float(distribution.log_prob(torch.tensor([action])).item())
        rows.append({"query": query, "candidates": candidates, "action": action,
                     "old_logp": logp, "old_value": float(value.item()), "return": float(index % 2)})
    return rows


def test_observable_critic_and_masked_categorical_are_padding_independent(model):
    rows = rollout_rows(model)
    batch = core.collate_transitions(rows)
    dist, values = model.distribution(batch["query"], batch["candidates"], batch["mask"])
    assert torch.equal(values, torch.zeros_like(values))
    assert torch.equal(dist.probs[~batch["mask"]], torch.zeros_like(dist.probs[~batch["mask"]]))
    assert torch.isfinite(dist.entropy()).all()
    altered = batch["candidates"].clone()
    altered[~batch["mask"]] = float("nan")
    other, other_values = model.distribution(batch["query"], altered, batch["mask"])
    torch.testing.assert_close(dist.probs, other.probs, rtol=0, atol=0)
    torch.testing.assert_close(values, other_values, rtol=0, atol=0)
    for index, row in enumerate(rows):
        isolated, value = model.distribution(
            row["query"][None], row["candidates"][None], torch.ones(1, len(row["candidates"]), dtype=torch.bool)
        )
        torch.testing.assert_close(isolated.probs[0], dist.probs[index, :len(row["candidates"])])
        torch.testing.assert_close(value[0], values[index])
    assert not model.train().training and all(not child.training for child in model.modules())


def test_invalid_candidate_masks_and_observations_are_rejected(model):
    batch = core.collate_transitions(rollout_rows(model))
    mask = batch["mask"].clone()
    mask[0] = False
    with pytest.raises(ValueError, match="at least one"):
        model.distribution(batch["query"], batch["candidates"], mask)
    query = batch["query"].clone()
    query[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        model.distribution(query, batch["candidates"], batch["mask"])
    candidates = batch["candidates"].clone()
    candidates[0, 0, 0] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        model.distribution(batch["query"], candidates, batch["mask"])


def test_clipped_surrogate_handles_both_advantage_signs_and_clips_correct_gradients():
    old_logp = torch.full((4,), -2., dtype=torch.float64)
    new_logp = old_logp + torch.tensor([1.4, 1.4, .6, .6], dtype=torch.float64).log()
    new_logp.requires_grad_(True)
    advantages = torch.tensor([2., -2., 2., -2.], dtype=torch.float64)
    loss, kl, clipped = core.clipped_policy_loss(new_logp, old_logp, advantages)
    torch.testing.assert_close(loss, torch.tensor(.2, dtype=torch.float64))
    assert kl.item() > 0 and clipped.item() == 1.
    loss.backward()
    assert new_logp.grad[0] == 0 and new_logp.grad[3] == 0
    torch.testing.assert_close(new_logp.grad[1], torch.tensor(.7, dtype=torch.float64))
    torch.testing.assert_close(new_logp.grad[2], torch.tensor(-.3, dtype=torch.float64))


def test_unchanged_actor_has_unit_behavior_ratio_and_zero_kl(model):
    batch = core.collate_transitions(rollout_rows(model))
    dist, _ = model.distribution(batch["query"], batch["candidates"], batch["mask"])
    new_logp = dist.log_prob(batch["actions"])
    torch.testing.assert_close((new_logp - batch["old_logp"]).exp(), torch.ones(len(new_logp)))
    _, kl, fraction = core.clipped_policy_loss(new_logp, batch["old_logp"], torch.ones(len(new_logp)))
    assert kl.abs().item() < 1e-6 and fraction.item() == 0


def test_behavior_check_detects_stale_actor_without_touching_gradients_or_targets(model):
    batch = core.collate_transitions(rollout_rows(model))
    stored = deepcopy(batch)
    original = deepcopy(model.state_dict())
    assert core.behavior_logprob_error(model, batch, batch_size=2) < 1e-6
    assert core.behavior_logprob_error(model, batch, temperature=.5) > 1e-4
    with torch.no_grad():
        for parameter in model.actor.parameters():
            parameter.add_(.1)
    assert core.behavior_logprob_error(model, batch, batch_size=1) > 1e-4
    assert all(parameter.grad is None for parameter in model.parameters())
    for key in batch:
        torch.testing.assert_close(batch[key], stored[key], rtol=0, atol=0)
    model.load_state_dict(original)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        assert core.behavior_logprob_error(model, batch) < 1e-6
    with pytest.raises(ValueError, match="positive integer"):
        core.behavior_logprob_error(model, batch, batch_size=0)


def test_forced_actions_never_change_actor_even_with_weight_decay(model):
    batch = core.collate_transitions(rollout_rows(model, counts=(1, 1, 1, 1)))
    initial = deepcopy(model.actor.state_dict())
    critic = deepcopy(model.critic.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=.1)
    result = core.update_ppo(model, optimizer, batch, {"epochs": 2}, torch.Generator().manual_seed(1))
    assert result["choices"] == 0 and result["forced_transitions"] == 4
    assert result["actor_loss"] == result["entropy"] == 0
    assert result["optimizer_updates"] == 2
    for name in initial:
        torch.testing.assert_close(initial[name], model.actor.state_dict()[name], rtol=0, atol=0)
    assert any(not torch.equal(critic[name], model.critic.state_dict()[name]) for name in critic)


def test_update_is_reproducible_uses_fixed_old_targets_and_finite_metrics(model):
    batch = core.collate_transitions(rollout_rows(model, counts=(3, 3, 3, 3, 2, 2)))
    stored = deepcopy(batch)
    other = deepcopy(model)
    left = torch.optim.Adam(model.parameters(), lr=3e-5)
    right = torch.optim.Adam(other.parameters(), lr=3e-5)
    options = {"epochs": 2, "batch": 3}
    original_actor = deepcopy(model.actor.state_dict())
    a = core.update_ppo(model, left, batch, options, torch.Generator().manual_seed(67))
    b = core.update_ppo(other, right, batch, options, torch.Generator().manual_seed(67))
    assert a == b and a["optimizer_updates"] > 0
    assert a["choice_return_classes"] == 2 and a["successful_transitions"] == 3
    assert a["return_mean"] == .5 and a["raw_advantage_std"] > 0
    assert not a["zero_policy_advantage"]
    assert all(math.isfinite(value) for value in a.values())
    assert any(not torch.equal(original_actor[key], model.actor.state_dict()[key]) for key in original_actor)
    for key in model.state_dict():
        torch.testing.assert_close(model.state_dict()[key], other.state_dict()[key], rtol=0, atol=0)
    for key in batch:
        torch.testing.assert_close(batch[key], stored[key], rtol=0, atol=0)


def test_all_failed_initial_round_reports_missing_reward_signal_without_fabricating_gradients(model):
    rows = rollout_rows(model, counts=(3, 3, 2, 1))
    for row in rows:
        row["return"] = 0.
    batch = core.collate_transitions(rows)
    initial = deepcopy(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-5)
    result = core.update_ppo(model, optimizer, batch, {"entropy_coef": 0., "epochs": 1},
                             torch.Generator().manual_seed(1))
    assert result["return_mean"] == result["successful_transitions"] == 0
    assert result["choice_return_classes"] == 1 and result["choices"] == 3
    assert result["raw_advantage_mean"] == result["raw_advantage_std"] == 0
    assert result["policy_advantage_std"] == 0 and result["zero_policy_advantage"]
    assert result["actor_loss"] == result["value_loss"] == 0
    for key in initial:
        torch.testing.assert_close(model.state_dict()[key], initial[key], rtol=0, atol=0)


def test_kl_guard_stops_before_an_unbounded_update(model):
    batch = core.collate_transitions(rollout_rows(model, counts=(3, 3, 3, 3)))
    batch["old_logp"] -= 3
    original = deepcopy(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-5)
    result = core.update_ppo(model, optimizer, batch, generator=torch.Generator().manual_seed(1))
    assert result["early_stop_kl"] and result["optimizer_updates"] == 0
    for key in original:
        torch.testing.assert_close(original[key], model.state_dict()[key], rtol=0, atol=0)


def test_infrastructure_rewards_nonterminal_bootstraps_and_unavailable_actions_are_rejected(model):
    rows = rollout_rows(model)
    rows[0]["return"] = .5
    with pytest.raises(ValueError, match="binary terminal"):
        core.collate_transitions(rows)
    rows[0]["return"] = 1.
    rows[0]["action"] = 4
    with pytest.raises(ValueError, match="original candidate"):
        core.collate_transitions(rows)
    rows[0]["action"] = 0
    rows[2]["old_logp"] = -1.
    with pytest.raises(ValueError, match="Forced"):
        core.collate_transitions(rows)


@pytest.mark.parametrize("options", [{"gamma": .99}, {"temperature": 0}, {"lr": float("nan")},
                                     {"epochs": 0}, {"clip_ratio": 1}, {"unexpected": 1}])
def test_invalid_optimization_protocol_is_rejected(options):
    with pytest.raises(ValueError):
        core.resolve_options(options)


@pytest.fixture
def initial_router(tmp_path, monkeypatch):
    _setup_fit.__wrapped__(tmp_path, monkeypatch)
    output = tmp_path / "supervised"
    supervised.train("synthetic-study", output, reader="TREE", target="packet", device="cpu")
    return output / "last.pt"


def test_warm_start_and_explicit_ppo_checkpoint_round_trip(initial_router, tmp_path):
    model, initial = core.initialize_actor_critic(initial_router, "student-hash", "TREE")
    for key in initial["model"]:
        torch.testing.assert_close(model.actor.state_dict()[key], initial["model"][key], rtol=0, atol=0)
    assert all(parameter.requires_grad for parameter in model.actor.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-5)
    state = core.make_ppo_checkpoint(model, optimizer, initial, manifest_id="synthetic-ppo",
                                     initial_router_sha256="original-router-sha", step=0)
    path = tmp_path / "ppo.pt"
    torch.save(state, path)
    actor, saved = core.load_ppo_router(path, expected_student_sha256="student-hash",
                                       expected_teacher_sha256="teacher-hash", expected_reader="TREE")
    assert saved["schema"] == core.SCHEMA and saved["step_semantics"] == "ppo_update_rounds"
    assert saved["provenance"]["objective"] == "terminal_task_success"
    assert not actor.training and all(not parameter.requires_grad for parameter in actor.parameters())
    assert saved["feature_schema"] == feature_spec(8)
    for key in initial["model"]:
        torch.testing.assert_close(actor.state_dict()[key], initial["model"][key], rtol=0, atol=0)
    with pytest.raises(ValueError, match="expert-FM"):
        supervised.load_utility_router(path)
    with pytest.raises(ValueError, match="explicit router PPO"):
        core.load_ppo_router(initial_router)

    for field, value in (("training_split", "val"), ("objective", "expert_full_h16_fm"),
                         ("compact", "different"), ("initial_router", "different")):
        changed = deepcopy(state)
        changed["provenance"][field] = value
        torch.save(changed, path)
        with pytest.raises(ValueError):
            core.load_ppo_router(path)
    changed = deepcopy(state)
    changed["utility_protocol"]["budget"] += 1
    torch.save(changed, path)
    with pytest.raises(ValueError, match="protocol"):
        core.load_ppo_router(path)
