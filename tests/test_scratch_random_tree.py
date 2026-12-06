"""Synthetic diagnostics of the trainable tokenizer and rollout TREE/FLAT readers."""

from copy import deepcopy

import pytest
import torch

from stmem.config import load_config
from stmem.data.dataset import EpisodeDataset, synthetic_episode
from stmem.data.feature_cache import FeatureRow
from stmem.models.batched_policy import encode_history_bank, pack_policy_batch, records_bank
from stmem.models.policy import MemoryPolicy
from stmem.models.random_tree_batch import prepare_tree_cut, random_tree_bank
from stmem.training.cached_loader import selected_context
from test_frozen_feature_cache import cache_input, prepare  # noqa: F401


@pytest.mark.parametrize("budget", [3, 10, 128])
@pytest.mark.parametrize("family", ["tree", "flat"])
def test_live_random_reader_matches_serial_rollout_including_tokenizer_gradients(budget, family):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    cfg = load_config("configs/debug/teacher.yaml")
    cfg["model"].update(width=16, heads=4, layers=1, text_layers=1, max_text_bytes=24,
                        block_size=3, current_tokens=5, visual_tokens=7, horizon=4, points=7,
                        checkpoint_blocks=True, proprioception_mode="none", condition_on_previous_commands=False,
                        budgets=[budget], budget=budget, encoder_options={"neighbor_cap": 4, "center_chunk": 3})
    cfg["training"].update(context_mix={family: 1.0}, intermediate_probability=0, encoder_block_batch_size=2)
    raw = MemoryPolicy(cfg)
    reference = deepcopy(raw)
    decisions = [
        synthetic_episode(10, 5, 6, seed=618).decision(8, 4),
        synthetic_episode(3, 0, 0, seed=619).decision(0, 4),
    ]
    # Repeated coordinates exercise the spatial splitter's time/ID tie order.
    for frame in decisions[0].conditioning:
        frame.points[:, :3] = 0
    positions = [50, 78]
    packed = pack_policy_batch(decisions, raw.encoder.block_size, model_config=cfg["model"])
    args = torch.randn(2, 4, 8), torch.tensor([0.3, 0.6])
    evidence = [reference.encode(decision) for decision in decisions]
    selected = [selected_context(e, cfg, p) for e, p in zip(evidence, positions)]
    bank = encode_history_bank(raw, decisions, packed.clocks, packed=packed.history)
    selected_bank = random_tree_bank(raw, bank, packed, positions)
    expected_bank = records_bank(reference, selected, packed.clocks)
    for field in ("content", "metadata", "valid", "log_count"):
        torch.testing.assert_close(getattr(selected_bank, field), getattr(expected_bank, field), atol=3e-6, rtol=2e-5)
    assert (selected_bank.log_count.exp() * selected_bank.valid).sum().round() == bank.valid.sum()
    prediction, stats = raw(packed.metadata, *args, packed_batch=packed, tree_positions=positions, return_stats=True)
    expected = torch.stack([reference(d, args[0][i], args[1][i], evidence=evidence[i], records=selected[i])
                            for i, d in enumerate(decisions)])
    torch.testing.assert_close(prediction, expected, rtol=4e-5, atol=4e-6)
    assert stats["history_context_tokens"].tolist() == [len(rows) for rows in selected]
    # The current view is also encoded. Test a history-only loss first so a
    # disconnected historical tokenizer cannot pass merely via that shared path.
    history_grad = torch.autograd.grad(selected_bank.content.square().sum(), raw.encoder.visual.raw_tau_x)[0]
    assert history_grad.isfinite() and history_grad.abs() > 0
    prediction.square().mean().backward()
    expected.square().mean().backward()
    for (name, p), (_, ref) in zip(raw.named_parameters(), reference.named_parameters()):
        assert (p.grad is None) == (ref.grad is None), name
        if p.grad is not None:
            torch.testing.assert_close(p.grad, ref.grad, atol=5e-6, rtol=3e-4, msg=name)


@pytest.mark.parametrize("family", ["tree", "flat"])
def test_live_random_reader_trains_projection_on_sidecars_and_matches_live_inputs(cache_input, family):  # noqa: F811
    """Synthetic RGB-pixel descriptors stand in for the frozen CLIP outputs."""
    torch.manual_seed(27)
    torch.set_num_threads(1)
    cfg, _, prepared, _ = cache_input
    prepare(cache_input)
    cfg["model"].update(width=16, heads=4, layers=1, text_layers=1, max_text_bytes=24,
                        horizon=4, checkpoint_blocks=True, proprioception_mode="none",
                        condition_on_previous_commands=False, budgets=[3], budget=3)
    cfg["training"].update(context_mix={family: 1.0}, intermediate_probability=0,
                           encoder_block_batch_size=1)
    policy = MemoryPolicy(cfg)
    episode = EpisodeDataset(prepared, visual_features_config=cfg).load_episode(0)
    decision = episode.decision(4, cfg["model"]["horizon"])
    packed = pack_policy_batch([decision], policy.encoder.block_size, model_config=cfg["model"])
    position = 43
    packed.tree_cut = prepare_tree_cut(cfg, packed, [position])
    assert packed.tree_cut is not None
    noisy, time = torch.randn(1, 4, 8), torch.tensor([0.3])
    prediction = policy(packed.metadata, noisy, time, packed_batch=packed, tree_positions=[position])

    # Online evaluation attaches descriptors directly to its observed frames.
    # Keep identical descriptor bytes to isolate the training and rollout paths.
    online = deepcopy(decision)
    for frame in [*online.conditioning, *online.execution_prefix, online.current]:
        assert isinstance(frame.visual_features, FeatureRow)
        frame.visual_features = frame.visual_features.load()
    with torch.no_grad():
        evidence = policy.encode(online)
        selected = selected_context(evidence, cfg, position)
        assert len(selected) == 3 < len(evidence.archive.leaves)
        reference = policy(online, noisy[0], time[0], evidence=evidence, records=selected)
    torch.testing.assert_close(prediction[0], reference, atol=4e-6, rtol=4e-5)
    prediction.square().mean().backward()
    for parameter in policy.encoder.visual.feature_projection.parameters():
        assert parameter.grad is not None and parameter.grad.isfinite().all() and parameter.grad.abs().sum() > 0


@pytest.mark.parametrize("family", ["tree", "flat"])
def test_worker_random_cut_matches_encoded_geometry_when_padded_and_tied(family):
    torch.manual_seed(7)
    torch.set_num_threads(1)
    cfg = load_config("configs/debug/teacher.yaml")
    cfg["model"].update(width=16, heads=4, layers=1, block_size=3, current_tokens=5,
                        visual_tokens=7, budget=10, budgets=[10], proprioception_mode="none",
                        condition_on_previous_commands=False, encoder_options={"center_sampling": {}})
    cfg["training"].update(context_mix={family: 1.0}, intermediate_probability=0,
                           encoder_block_batch_size=2)
    policy = MemoryPolicy(cfg)
    decisions = [
        synthetic_episode(10, 5, 6, seed=618).decision(8, 4),
        synthetic_episode(10, 1, 3, seed=619).decision(3, 4),
        synthetic_episode(3, 0, 0, seed=620).decision(0, 4),
    ]
    for frame in decisions[0].conditioning:
        frame.points[:, :3] = 0
    decisions[1].execution_prefix[0].valid.zero_()
    positions = [50, 78, 100]
    packed = pack_policy_batch(decisions, policy.encoder.block_size, model_config=cfg["model"])
    bank = encode_history_bank(policy, decisions, packed.clocks, packed=packed.history)
    reference = random_tree_bank(policy, bank, packed, positions)
    packed.tree_cut = prepare_tree_cut(cfg, packed, positions)
    assert len(packed.tree_cut.source_rows) == bank.valid.sum()
    assert packed.tree_cut.source_rows.unique().numel() == len(packed.tree_cut.source_rows)
    actual = random_tree_bank(policy, bank, packed, positions)
    for field in ("content", "metadata", "valid", "log_count"):
        torch.testing.assert_close(getattr(actual, field), getattr(reference, field), atol=0, rtol=0)
    with pytest.raises(ValueError, match="does not match"):
        random_tree_bank(policy, bank, packed, positions[::-1])


@pytest.mark.parametrize("family", ["tree", "flat"])
def test_live_random_cut_fills_512_tokens_and_covers_every_leaf(family):
    torch.manual_seed(7)
    torch.set_num_threads(1)
    cfg = load_config("configs/debug/teacher.yaml")
    cfg["model"].update(width=16, heads=4, layers=1, block_size=8, current_tokens=32,
                        visual_tokens=256, budget=512, budgets=[512], proprioception_mode="none",
                        condition_on_previous_commands=False, encoder_options={"center_sampling": {}})
    cfg["training"].update(context_mix={family: 1.0}, intermediate_probability=0,
                           encoder_block_batch_size=2)
    policy = MemoryPolicy(cfg)
    decisions = [synthetic_episode(18, 8, 40, seed=618).decision(17, 4)]
    packed = pack_policy_batch(decisions, policy.encoder.block_size, model_config=cfg["model"])
    packed.tree_cut = prepare_tree_cut(cfg, packed, [50])
    with torch.no_grad():
        bank = encode_history_bank(policy, decisions, packed.clocks, packed=packed.history)
        selected = random_tree_bank(policy, bank, packed, [50])
    leaf_rows = torch.where(bank.valid.flatten())[0]
    assert leaf_rows.numel() > 512
    assert selected.valid.sum().item() == 512
    torch.testing.assert_close(packed.tree_cut.source_rows.sort().values, leaf_rows)
    assert selected.log_count[selected.valid].exp().round().sum().item() == leaf_rows.numel()
