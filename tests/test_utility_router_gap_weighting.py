"""Synthetic CPU checks for a discovery-only, matched-exposure weighting ablation."""

from copy import deepcopy
import math

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from stmem.training import utility_router_preferences as module
from stmem.training import utility_routers as fitting
from stmem.training.checkpoints import atomic_json
from test_utility_router_fit import setup_fit as _setup_fit, study
from test_utility_router_preferences import adoption as _adoption, comparison_study


@pytest.fixture
def setup_fit(tmp_path, monkeypatch):
    return _setup_fit.__wrapped__(tmp_path, monkeypatch)


@pytest.fixture
def adoption(tmp_path, monkeypatch):
    return _adoption.__wrapped__(tmp_path, monkeypatch)


def weighted_study(specification, objective="preference"):
    result = comparison_study(specification, objective)
    result["protocol"]["preference_comparison"].update(
        pair_weight="capped_gap", gap_weighting=deepcopy(module.GAP_WEIGHTING)
    )
    return result


def calibration_table():
    # FIT pair gaps are 1, 2 and 3, regardless of the large cross-context offsets.
    # The 75th percentile is 2.5. Development has a much larger gap.
    return {
        "groups": [
            {"start": 0, "count": 2, "partition": "fit"},
            {"start": 2, "count": 2, "partition": "fit"},
            {"start": 4, "count": 2, "partition": "fit"},
            {"start": 6, "count": 2, "partition": "development"},
            {"start": 8, "count": 1, "partition": "fit"},
        ],
        "discovery_packet_gain": np.array(
            [100., 101., -100., -98., 1000., 1003., -50000., 50000., 1e9]
        ),
        "confirmation_packet_gain": np.full(9, 1e8),
    }


def test_scale_uses_only_informative_within_context_fitting_pairs():
    table = calibration_table()
    engine = module.PairwiseFit(weighted_study(study()), table)
    assert engine.gap_scale == pytest.approx(2.5)
    assert engine.metadata["fit_gap_scale"] == pytest.approx(2.5)
    assert engine.metadata["fit_gap_scale_pairs"] == 3

    changed = deepcopy(table)
    changed["discovery_packet_gain"][6:] = [1e30, -1e30, -1e30]
    changed["confirmation_packet_gain"][:] = -1e30
    # Offsets change absolute utility, but not any within-context preference.
    changed["discovery_packet_gain"][:2] += 10000
    altered = module.PairwiseFit(weighted_study(study()), changed)
    assert altered.gap_scale == engine.gap_scale
    assert torch.equal(altered.sample(256, 2), engine.sample(256, 2))


def test_weighted_loss_has_capped_relative_influence_and_preserves_signed_pairs():
    engine = module.PairwiseFit(weighted_study(study()), calibration_table())
    # Gaps/scale are .01, 1, 100: capped weights must be .25, 1, 4.
    # The first and last pairs consist entirely of harmful candidate gains.
    gains = torch.tensor([-.975, -1., 2.5, 0., -1., -251.], dtype=torch.float64)
    scores = torch.tensor([1., 0., 0., 0., -1., 0.], dtype=torch.float64, requires_grad=True)
    expected_weights = torch.tensor([.25, 1., 4.], dtype=torch.float64)
    expected = (expected_weights * F.softplus(torch.tensor([-1., 0., 1.], dtype=torch.float64))).sum()
    expected /= expected_weights.sum()
    loss, metrics, update = engine.loss(scores, gains, scale=123.)
    torch.testing.assert_close(loss, expected)
    assert update and metrics["training/informative_pairs"] == 3

    zeros = torch.zeros(6, dtype=torch.float64, requires_grad=True)
    loss, _, _ = engine.loss(zeros, gains, scale=1.)
    loss.backward()
    expected_gradient = expected_weights / (2 * expected_weights.sum())
    torch.testing.assert_close(zeros.grad[::2], -expected_gradient)
    torch.testing.assert_close(zeros.grad[1::2], expected_gradient)
    assert zeros.grad[0] != 0  # Ordinary small-gap comparisons remain included.


def test_pair_order_and_batch_duplication_do_not_change_weighted_loss():
    engine = module.PairwiseFit(weighted_study(study()), calibration_table())
    gains = torch.tensor([.01, -.02, -10., -11., 0., 100.])
    scores = torch.tensor([1., -1., .3, -.7, .5, -.8])
    loss, _, _ = engine.loss(scores, gains, 1.)
    reversed_loss, _, _ = engine.loss(
        scores.reshape(-1, 2).flip(1).flatten(), gains.reshape(-1, 2).flip(1).flatten(), 1.
    )
    repeated_loss, _, _ = engine.loss(scores.repeat(3), gains.repeat(3), 1.)
    torch.testing.assert_close(loss, reversed_loss)
    torch.testing.assert_close(loss, repeated_loss)


def test_numerical_ties_have_no_gradient_or_optimizer_update():
    table = calibration_table()
    table["discovery_packet_gain"][:] = -.02
    engine = module.PairwiseFit(weighted_study(study()), table)
    assert engine.gap_scale == 1. and engine.metadata["fit_gap_scale_pairs"] == 0
    scores = torch.tensor([2., -2., 1., -1.], requires_grad=True)
    loss, metrics, update = engine.loss(scores, torch.tensor([0., 0., -2e-5, 2e-5]), 1.)
    assert math.isfinite(loss.item()) and loss.item() == 0
    assert not update and metrics["training/informative_pairs"] == 0
    loss.backward()
    assert torch.equal(scores.grad, torch.zeros_like(scores))


def test_near_tied_fit_pairs_are_excluded_from_scale_calibration():
    table = calibration_table()
    table["discovery_packet_gain"][:6] = [0., 0., 0., 1e-5, 0., 3.]
    engine = module.PairwiseFit(weighted_study(study()), table)
    assert engine.gap_scale == 3. and engine.metadata["fit_gap_scale_pairs"] == 1


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_fit_gains_rejected(invalid):
    table = calibration_table()
    table["discovery_packet_gain"][0] = invalid
    with pytest.raises(ValueError):
        module.PairwiseFit(weighted_study(study()), table)


def test_weighting_preserves_step_addressed_candidate_exposure_and_rng():
    table = calibration_table()
    plain = module.PairwiseFit(comparison_study(study(), "preference"), table)
    weighted = module.PairwiseFit(weighted_study(study()), table)
    rng = torch.get_rng_state()
    for step in (0, 1, 5000, 19999):
        assert torch.equal(plain.sample(256, step), weighted.sample(256, step))
    assert torch.equal(torch.get_rng_state(), rng)


def test_legacy_equal_loss_is_unchanged():
    engine = module.PairwiseFit(comparison_study(study(), "preference"), calibration_table())
    gains = torch.tensor([-.1, -.2, 1., 0., 0., 1e-5])
    scores = torch.tensor([.8, .1, -.4, .9, 100., -100.])
    loss, _, update = engine.loss(scores, gains, scale=1.)
    expected = F.softplus(-(scores.reshape(-1, 2)[:2, 0] - scores.reshape(-1, 2)[:2, 1])).mean()
    torch.testing.assert_close(loss, expected, rtol=0, atol=0)
    assert update


def test_weighted_regression_is_rejected():
    with pytest.raises(ValueError):
        module.PairwiseFit(weighted_study(study(), "regression"), calibration_table())


def test_manifest_weighting_is_explicit_and_immutable(adoption):
    path, unweighted, original, _, _, _ = adoption
    weighted = module.build_manifest(
        unweighted["study"]["path"], original, unweighted["parent_runtime"], unweighted["source"],
        steps=4, batch=6, pair_weight="capped_gap",
    )
    assert weighted["experiment_id"] != unweighted["experiment_id"]
    assert weighted["labels"] == unweighted["labels"]
    assert weighted["protocol"]["preference_comparison"]["gap_weighting"] == module.GAP_WEIGHTING
    atomic_json(weighted, path)
    assert module.verify_manifest(path) == weighted
    with pytest.raises(ValueError):
        module.objective_study(weighted, "regression")
    changed = deepcopy(weighted)
    changed["protocol"]["preference_comparison"]["gap_weighting"]["max_weight"] = 100.
    atomic_json(module.seal_manifest(changed), path)
    with pytest.raises(ValueError):
        module.verify_manifest(path)


def test_actual_training_has_identical_initialization_and_candidate_pairs(tmp_path, setup_fit, monkeypatch):
    from stmem.memory import utility_routing

    specification, _, table = setup_fit
    build, sample = utility_routing.build_scorer, module.PairwiseFit.sample
    initial, exposure = [], []

    def recorded_build(*args, **kwargs):
        model = build(*args, **kwargs)
        initial.append(deepcopy(model.state_dict()))
        return model

    def recorded_sample(self, batch, step):
        ids = sample(self, batch, step)
        exposure.append(ids.clone())
        return ids

    monkeypatch.setattr(utility_routing, "build_scorer", recorded_build)
    monkeypatch.setattr(module.PairwiseFit, "sample", recorded_sample)
    for name, adopted in (
        ("equal", comparison_study(specification, "preference")),
        ("weighted", weighted_study(specification)),
    ):
        fitting.train("comparison", tmp_path / name, reader="TREE", target="packet", device="cpu",
                      table_loader=lambda *_: (adopted, table))
    assert len(initial) == 2 and len(exposure) == 8
    for key in initial[0]:
        torch.testing.assert_close(initial[0][key], initial[1][key], rtol=0, atol=0)
    for plain, weighted in zip(exposure[:4], exposure[4:]):
        assert torch.equal(plain, weighted)


def test_weighted_training_and_resume_ignore_development_and_confirmation(tmp_path, setup_fit):
    specification, _, table = setup_fit
    adopted = weighted_study(specification)

    def loader(*_):
        return deepcopy(adopted), deepcopy(table)

    stop = tmp_path / "stop"
    stop.touch()
    resumed = tmp_path / "resumed"
    assert fitting.train("comparison", resumed, reader="TREE", target="packet", device="cpu",
                         stop_file=stop, table_loader=loader) == 75
    stop.unlink()
    assert fitting.train("comparison", resumed, reader="TREE", target="packet", device="cpu",
                         resume=True, table_loader=loader) == 0
    uninterrupted = tmp_path / "uninterrupted"
    assert fitting.train("comparison", uninterrupted, reader="TREE", target="packet", device="cpu",
                         table_loader=loader) == 0
    expected = torch.load(uninterrupted / "last.pt", weights_only=False)
    actual = torch.load(resumed / "last.pt", weights_only=False)
    for key in expected["model"]:
        torch.testing.assert_close(actual["model"][key], expected["model"][key], rtol=0, atol=0)
    router, deploy = fitting.load_utility_router(
        resumed / "last.pt", device="cpu", expected_reader="TREE",
        expected_student_sha256="student-hash", expected_teacher_sha256="teacher-hash",
    )
    assert not router.training and not any(parameter.requires_grad for parameter in router.parameters())
    assert deploy["protocol"]["preference_comparison"]["pair_weight"] == "capped_gap"
    invalid = deepcopy(actual)
    for protocol in (invalid["protocol"], invalid["utility_protocol"], invalid["identity"]["protocol"]):
        protocol["preference_comparison"]["gap_weighting"]["max_weight"] = 100.
    torch.save(invalid, tmp_path / "invalid_weight_protocol.pt")
    with pytest.raises(ValueError, match="protocol"):
        fitting.load_utility_router(tmp_path / "invalid_weight_protocol.pt", device="cpu")

    for name in ("confirmation_packet_gain", "confirmation_first_gain", "confirmation_packet_loss"):
        table[name][:] = np.linspace(-1000, 1000, len(table[name]))
    for name in ("discovery_packet_gain", "discovery_first_gain"):
        table[name][table["development_ids"]] *= -1e7
    changed_output = tmp_path / "changed_held_out"
    fitting.train("comparison", changed_output, reader="TREE", target="packet", device="cpu",
                  table_loader=loader)
    changed = torch.load(changed_output / "last.pt", weights_only=False)
    for key in expected["model"]:
        torch.testing.assert_close(changed["model"][key], expected["model"][key], rtol=0, atol=0)
    unweighted = comparison_study(specification, "preference")
    with pytest.raises(ValueError, match="identity"):
        fitting.train("comparison", resumed, reader="TREE", target="packet", device="cpu", resume=True,
                      table_loader=lambda *_: (unweighted, table))
