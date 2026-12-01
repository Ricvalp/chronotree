"""Synthetic CPU diagnostics for discovery-only context contrasts and receipts."""
from copy import deepcopy
import json

import numpy as np
import pytest

from test_utility_gain_distribution import synthetic_dataset
from stmem.inspection.utility_context_audit import (
    audit_context, contrast, from_distribution_report, from_labels, run, summarize, variance_decomposition,
)
from stmem.inspection.utility_gain_distribution import run as distribution_run


def context(name="s0", episode="ep0", task="Task", discovery=(2., 1., 0.), confirmation=(0., 1., 3.)):
    result = {"partition": "fit", "reader": "TREE", "task": task, "episode_id": episode,
              "state_id": name, "decision_index": 8, "context_id": name+"_c0", "packet_cost": 4,
              "background_tokens": 8, "prefix_stratum": 0,
              "candidate_ids": [f"c{i}" for i in range(len(discovery))]}
    for scope in ("full", "prefix"):
        for operation in ("first", "packet"):
            result[f"{scope}_{operation}_discovery"] = np.asarray(discovery, dtype=float)
            result[f"{scope}_{operation}_confirmation"] = np.asarray(confirmation, dtype=float)
    return result


def test_selection_uses_discovery_and_confirmation_never_selects_an_oracle():
    d, c = np.array([2., 1., 0.]), np.array([0., 1., 3.])
    result = contrast(d, c, epsilon=1e-4)
    assert result["selected_confirmation_gain"] == 0.
    assert result["random_confirmation_gain"] == pytest.approx(4/3)
    assert result["selected_minus_random_confirmation_gain"] == pytest.approx(-4/3)
    assert result["selected_minus_low_confirmation_gain"] == -3.
    assert result["pair_preference_reversed_fraction"] == 1.
    assert result["pair_preference_confirmed_fraction"] == 0.


@pytest.mark.parametrize("discovery,confirmation", [([0., 0.], [3., 4.]), ([-1., -2.], [-3., -4.]), ([0.], [5.])])
def test_tied_negative_and_single_candidate_contexts_stay_in_denominators(discovery, confirmation):
    result = contrast(discovery, confirmation, epsilon=1e-4)
    assert result["candidate_count"] == len(discovery)
    if len(set(discovery)) == 1:
        assert result["selected_minus_random_confirmation_gain"] == 0.
        assert result["discovery_all_near_tied"] == 1
        assert result["pair_preference_confirmed_fraction"] is None
    else:
        assert result["discovery_all_negative"] == 1
        assert result["selected_minus_random_confirmation_gain"] == .5
    json.dumps(result, allow_nan=False)


def test_near_ties_average_candidates_and_full_credit_keeps_same_packet_selection():
    c = context(discovery=(1., 1.-5e-5, 0.), confirmation=(1., 2., 10.))
    c["prefix_packet_confirmation"] = np.array([-3., -4., 10.])
    c["prefix_first_discovery"] = np.array([0., 0., 10.])
    rows = audit_context(c, epsilon=1e-4)
    actual = next(row for row in rows if row["scope"] == "full" and row["operation"] == "first")
    assert actual["selected_candidate_ids"] == ["c0", "c1"]
    assert actual["choice_packet_prefix_confirmation_gain"] == -3.5
    assert actual["choice_packet_full_confirmation_gain"] == 1.5
    hypothetical = next(row for row in rows if row["scope"] == "prefix" and row["operation"] == "first")
    assert hypothetical["selected_candidate_ids"] == ["c2"]
    assert "choice_packet_prefix_confirmation_gain" not in hypothetical


def test_common_context_offsets_explain_marginal_variance_without_selection_signal():
    contexts = [context(discovery=(100., 100.), confirmation=(100., 100.)),
                context("s1", "ep1", discovery=(-100., -100.), confirmation=(-100., -100.))]
    variance = variance_decomposition(contexts, "full", "first", "confirmation")
    assert variance["total_variance"] == 10000.
    assert variance["within_context_variance"] == 0.
    assert variance["within_fraction"] == 0.
    rows, groups = summarize(contexts, epsilon=1e-4, bootstrap_draws=20)
    result = groups["fit/TREE/full/first"]
    assert result["counts"]["contexts"] == 2
    assert result["metrics"]["selected_minus_random_confirmation_gain"]["mean"] == 0.
    assert result["metrics"]["selected_minus_random_confirmation_gain"]["interval"] == [0., 0.]
    conditional = result["metrics"]["pair_preference_confirmed_fraction"]
    assert conditional["included_contexts"] == 0 and conditional["total_contexts"] == 2
    assert conditional["mean"] is None
    assert len(rows) == 8


def test_context_episode_task_aggregation_is_not_candidate_or_frame_pseudoreplication():
    # E0 has three decisions with advantage1; E1 has one with advantage3.
    contexts = [context(f"a{i}", "E0", discovery=(1., 0.), confirmation=(2., 0.)) for i in range(3)]
    contexts.append(context("b", "E1", discovery=(1., 0.), confirmation=(6., 0.)))
    _, groups = summarize(contexts, epsilon=0., bootstrap_draws=20)
    result = groups["fit/TREE/full/first"]["metrics"]["selected_minus_random_confirmation_gain"]
    assert result["mean"] == 2.
    assert result["episodes"] == 2 and result["tasks"] == 1


def test_verified_distribution_export_matches_raw_labels_and_input_is_preserved(tmp_path):
    labels, distribution = tmp_path / "labels", tmp_path / "distribution"
    synthetic_dataset(labels)
    distribution_run(labels, distribution)
    raw, raw_source = from_labels(labels)
    copied, copied_source = from_distribution_report(distribution)
    raw_rows, raw_groups = summarize(raw, epsilon=1e-4, bootstrap_draws=20)
    copied_rows, copied_groups = summarize(copied, epsilon=1e-4, bootstrap_draws=20)
    assert raw_rows == copied_rows and raw_groups == copied_groups
    assert raw_source["dataset_sha256"] == copied_source["dataset_sha256"]
    assert not copied_source["raw_draw_validation"] and raw_source["raw_draw_validation"]
    before = (distribution / "complete.json").read_bytes()
    output = tmp_path / "audit"
    result = run(output, distribution_report=distribution, bootstrap_draws=20)
    assert result["status"] == "complete" and result["contexts"] == 4
    assert before == (distribution / "complete.json").read_bytes()
    summary = json.loads((output / "summary.json").read_text())
    assert summary["source"]["study_id"] == "synthetic-diagnostic"
    assert (output / "report.md").exists() and (output / "contexts.csv").exists()
    assert json.loads((output / "complete.json").read_text())["status"] == "complete"
    with pytest.raises(FileExistsError):
        run(output, distribution_report=distribution)


def test_corrupted_export_and_episode_leakage_are_rejected(tmp_path):
    labels, distribution = tmp_path / "labels", tmp_path / "distribution"
    synthetic_dataset(labels)
    distribution_run(labels, distribution)
    with (distribution / "candidates.csv.gz").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        from_distribution_report(distribution)
    source = context()
    leak = deepcopy(source)
    leak.update(state_id="different", context_id="different_context", partition="development")
    with pytest.raises(ValueError, match="Episode leakage"):
        summarize([source, leak], epsilon=1e-4, bootstrap_draws=20)
