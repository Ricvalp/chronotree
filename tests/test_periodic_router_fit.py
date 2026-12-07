"""Synthetic CPU diagnostics for checkpoint-matched periodic supervision."""

import json

import pytest
import torch

from test_cached_context_loader import fixture  # noqa: F401 -- synthetic pytest fixture
from test_packed_context import indexed  # noqa: F401 -- synthetic pytest fixture
from stmem.evaluation.robomme_adapter import ResetResult
from stmem.evaluation.runner import OnlinePolicy
from stmem.evaluation.utility_router import evaluation_settings
from stmem.inspection.refinement_data import UtilityDataReader
from stmem.training import periodic_router_fit as fitter
from stmem.training.utility_routers import load_utility_router


def test_exact_labels_use_matched_fitting_decisions_and_keep_ties(indexed, monkeypatch):  # noqa: F811
    cfg, data, policy, cache, hierarchy = indexed
    cfg["model"]["budget"] = 16
    cfg["training"]["periodic_rollouts"] = {"router_fit_labels": 17}
    inventories = []
    draws = []
    used_draws = []

    def signed_ties(policy, item, histories, seeds):
        used_draws.append((tuple(seeds), len(histories) - 1))
        return torch.zeros(len(histories) - 1) if len(used_draws) % 2 else -torch.ones(len(histories) - 1)

    monkeypatch.setattr(fitter, "packet_labels", signed_ties)
    for family in ("tree", "flat"):
        cfg["training"]["context_mix"] = {family: 1}
        protocol = fitter.fit_protocol(cfg)
        assert protocol["fit_labels"] == 17 and "fit_states" not in protocol
        references = fitter.fitting_decisions(data, protocol)
        assert len(set(references)) == len(references)
        assert all(data.label_partition(i) == "train" for i, _ in references)
        used_draws.clear()
        reader = UtilityDataReader(data, cfg, cache.root, hierarchy)
        try:
            table, inventory = fitter.collect_labels(policy, data, reader, protocol)
        finally:
            reader.close()
        assert inventory["candidate_labels_by_task"] == {"TaskA": 9, "TaskB": 8}
        assert inventory["candidate_labels"] == 17
        assert all(len(column) == 17 for column in table)
        assert set(table[2].tolist()) == {-1, 0}
        draws.append(used_draws.copy())
        inventories.append(inventory)
    assert draws[0] == draws[1]
    assert inventories[0] == inventories[1]


def test_exact_labels_reject_shortfall_and_conflicting_targets(indexed, monkeypatch):  # noqa: F811
    cfg, data, policy, cache, hierarchy = indexed
    options = cfg["training"]["periodic_rollouts"] = {"router_fit_labels": 3, "router_fit_states": 256}
    cfg["training"]["context_mix"] = {"tree": 1}
    with pytest.raises(ValueError, match="only one"):
        fitter.fit_protocol(cfg)
    options.clear()
    assert fitter.fit_protocol(cfg)["fit_states"] == 256
    options["router_fit_labels"] = True
    with pytest.raises(ValueError, match="positive number"):
        fitter.fit_protocol(cfg)
    options["router_fit_labels"] = 3
    monkeypatch.setattr(fitter, "panel_candidates", lambda *args: [])
    reader = UtilityDataReader(data, cfg, cache.root, hierarchy)
    try:
        with pytest.raises(ValueError, match="TaskA: exhausted .*0/2"):
            fitter.collect_labels(policy, data, reader, fitter.fit_protocol(cfg))
    finally:
        reader.close()


@pytest.mark.parametrize("family", ["tree", "flat"])
def test_frozen_cached_and_freshly_encoded_supervision(indexed, family):  # noqa: F811
    cfg, data, policy, cache, hierarchy = indexed
    cfg["training"].update(context_mix={family: 1}, periodic_rollouts={"router_fit_states": 8})
    cfg["model"]["budget"] = 16
    policy.freeze_encoders()
    protocol = fitter.fit_protocol(cfg)
    sample = fitter.fitting_decisions(data, protocol)
    assert len(set(sample)) == 8
    assert all(data.label_partition(episode) == "train" for episode, _ in sample)
    reader = UtilityDataReader(data, cfg, cache.root, hierarchy)
    try:
        cached, inventory = fitter.collect_labels(policy, data, reader, protocol)
    finally:
        reader.close()
    live, live_inventory = fitter.collect_labels(policy, data, None, protocol)
    assert inventory == live_inventory
    assert inventory["candidate_labels"] > inventory["contexts"] > 0

    # The cached hierarchy and the online order can permute the alternatives.
    # Compare rows by observable query/region (with tolerance for FP32 reductions).
    def sort_rows(table):
        rows = torch.cat(table[:2], dim=1).numpy().round(4)
        return sorted(range(len(rows)), key=lambda i: tuple(rows[i]))

    cached_order, live_order = sort_rows(cached), sort_rows(live)
    for left, right in zip(cached, live):
        torch.testing.assert_close(left[cached_order], right[live_order], rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("initialization,family", [
    ("scratch", "tree"), ("teacher_trainable_tokenizer", "tree"), ("teacher_trainable_tokenizer", "flat"),
])
def test_panel_endpoints_resume_and_deploy(tmp_path, fixture, monkeypatch, initialization, family):  # noqa: F811
    cfg, data, policy, _ = fixture
    cfg["training"].update(
        context_mix={family: 1},
        student_initialization=initialization,
        periodic_rollouts={"router_fit_labels": 9, "execute_actions": 2},
    )
    cfg["model"]["budget"] = 16
    config = tmp_path / "config.json"
    config.write_text(json.dumps(cfg))
    checkpoint = tmp_path / "student.pt"
    dependencies = {} if initialization == "scratch" else {"teacher": "a" * 64}
    torch.save(
        {
            "stage": "compact",
            "step": 42,
            "model": policy.state_dict(),
            "config": cfg,
            "provenance": {"data": data.identity, "dependencies": dependencies},
        },
        checkpoint,
    )
    output = tmp_path / "routers"
    monkeypatch.setattr(fitter, "ENDPOINTS", (1, 3))
    result = fitter.run(config, checkpoint, output, device="cpu")
    assert result["labels"]["candidate_labels"] == 9
    assert set(result["router_sha256"]) == {"1", "3"}
    assert result["identity"]["teacher_sha256"] == dependencies.get("teacher")
    episode = data.episode(0)
    first, last = sorted(output.glob("*.pt"))
    for path in (first, last):
        router, saved = load_utility_router(
            path, expected_student_sha256=result["student_sha256"], expected_reader=family
        )
        cfg["evaluation"].update(split="val", utility_routing=evaluation_settings(saved))
        online = OnlinePolicy(policy, cfg, family.upper(), 16, router=router)
        online.reset(ResetResult(episode.conditioning, episode.execution[0], episode.goal), seed=43)
        for frame in episode.execution[1:9]:
            online.observe(frame)
        actions, metrics = online.decide()
        assert torch.isfinite(actions).all() and len(actions) == cfg["model"]["horizon"]
        assert sum(metrics["represented_leaf_counts"]) == metrics["archive_fine_leaves"]
        assert 0 < metrics["history_tokens"] <= 16
        assert saved["identity"]["student_step"] == 42
    earlier = torch.load(first, weights_only=False)["model"]
    later = torch.load(last, weights_only=False)["model"]
    assert any(not torch.equal(value, later[key]) for key, value in earlier.items())
    assert fitter.run(config, checkpoint, output, device="cpu") == result
    first.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Previous periodic router fit"):
        fitter.run(config, checkpoint, output, device="cpu")


def test_interrupted_label_collection_reuses_task_rows(indexed, monkeypatch, tmp_path):  # noqa: F811
    cfg, data, policy, cache, hierarchy = indexed
    cfg['training'].update(context_mix={'tree': 1}, periodic_rollouts={'router_fit_labels': 17})
    cfg['model']['budget'] = 16
    policy.eval()
    policy.freeze_encoders()
    protocol = fitter.fit_protocol(cfg)
    original = fitter._task_labels
    visited = []

    def interrupted(*args):
        visited.append(args[4])
        if visited == ['TaskA', 'TaskB']:
            raise InterruptedError('synthetic preemption')
        return original(*args)

    reader = UtilityDataReader(data, cfg, cache.root, hierarchy)
    try:
        reference, expected = fitter.collect_labels(policy, data, reader, protocol)
        monkeypatch.setattr(fitter, '_task_labels', interrupted)
        with pytest.raises(InterruptedError, match='synthetic preemption'):
            fitter.collect_labels(policy, data, reader, protocol, progress_dir=tmp_path, fit_id='test-checkpoint')
        with pytest.raises(ValueError, match='Mismatched router labels'):
            fitter.collect_labels(policy, data, reader, protocol, progress_dir=tmp_path, fit_id='other-checkpoint')
        table, counts = fitter.collect_labels(policy, data, reader, protocol, progress_dir=tmp_path, fit_id='test-checkpoint')
        assert visited == ['TaskA', 'TaskB', 'TaskB'] and counts == expected
        for actual, wanted in zip(table, reference):
            torch.testing.assert_close(actual, wanted, atol=0, rtol=0)
    finally:
        reader.close()
