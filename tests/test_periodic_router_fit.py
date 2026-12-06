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
        periodic_rollouts={"router_fit_states": 4, "execute_actions": 2},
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
