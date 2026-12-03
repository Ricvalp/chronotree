"""Synthetic CPU checks: this suite never runs real policy inference."""
from collections import Counter
from copy import deepcopy
import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/check_utility_label_reliability.py"
spec = importlib.util.spec_from_file_location("check_utility_label_reliability", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def state(task="A", episode="0", index=0, partition="fit"):
    return {"state_id": f"{task}_{episode}_{index}", "task": task, "episode_id": episode,
            "decision_index": index, "partition": partition}


def test_subset_is_fit_only_task_episode_balanced_gain_blind_and_order_independent():
    states = [state(task, str(episode), index) for task in ("A", "B")
              for episode in range(3) for index in range(2)]
    states += [state("A", "reserved", partition="development")]
    inventory = {s["state_id"]: {"contexts": 4, "arbitrary_gain": 100} for s in states}
    chosen = module.select_states(states, inventory, 8, 41)
    assert len({s["state_id"] for s in chosen}) == 8
    assert Counter(s["task"] for s in chosen) == {"A": 4, "B": 4}
    assert {s["partition"] for s in chosen} == {"fit"}
    for task in ("A", "B"):
        counts = Counter(s["episode_id"] for s in chosen if s["task"] == task)
        assert sorted(counts.values()) == [1, 1, 2]
    for entry in inventory.values():
        entry["arbitrary_gain"] = -123
    assert module.select_states(list(reversed(states)), inventory, 8, 41) == chosen
    inventory[chosen[0]["state_id"]]["contexts"] = 0
    assert chosen[0] not in module.select_states(states, inventory, 8, 41)
    with pytest.raises(ValueError, match="cover every"):
        module.select_states(states, inventory, 1, 41)
    with pytest.raises(ValueError, match="no replacement"):
        module.select_states(states, inventory, 30, 41)


def test_fresh_banks_have_independent_seeds_and_do_not_reuse_original_noise():
    from stmem.inspection.refinement_measurements import draw_plan

    s = state(index=8)
    draws = module.fresh_draws(s, 20261203)
    assert Counter(d["bank"] for d in draws) == {module.EXTENSION: 12, module.CONFIRMATION: 16}
    assert len({d["seed"] for d in draws}) == 28
    # Even the same experiment seed is safe because the bank identity differs.
    original = draw_plan(20261203, s["task"], s["episode_id"], s["decision_index"])
    assert not {d["seed"] for d in draws} & {d["seed"] for d in original}
    assert draws == module.fresh_draws(s, 20261203)
    measured = module.measurement_draws(s, 20261203, {"seed": 20261115, "discovery_draws": 4, "confirmation_draws": 4})
    assert len(measured) == 32 and len({d["seed"] for d in measured}) == 32
    assert [d["bank"] for d in measured[:4]] == ["discovery"] * 4
    assert measured[4:] == draws


def test_nested_discovery_means_are_correct_and_confirmation_never_selects():
    original = np.array([[1.] * 4, [0.] * 4])
    extension = np.array([[-2.] * 12, [2.] * 12])
    confirmation = np.array([[-4.] * 16, [1.] * 16])
    result = module.nested_metrics(original, extension, confirmation, ["a", "b"])
    assert result["4"]["discovery_mean_gains"] == [1., 0.]
    assert result["8"]["discovery_mean_gains"] == [-.5, 1.]
    assert result["16"]["discovery_mean_gains"] == [-1.25, 1.5]
    assert result["4"]["selected_candidate_ids"] == ["a"]
    assert result["8"]["selected_candidate_ids"] == ["b"]
    assert result["16"]["selected_candidate_ids"] == ["b"]
    assert result["4"]["pair_order_agreement_decisive"] == 0.
    assert result["8"]["pair_order_agreement_decisive"] == 1.
    other = module.nested_metrics(original, extension, -confirmation, ["a", "b"])
    for size in ("4", "8", "16"):
        assert other[size]["selected_candidate_ids"] == result[size]["selected_candidate_ids"]
        assert other[size]["discovery_mean_gains"] == result[size]["discovery_mean_gains"]
    assert other["4"]["selected_confirmation_gain"] == 4.


@pytest.mark.parametrize("count", [1, 3])
def test_ties_and_singletons_stay_in_denominators(count):
    original, extension = np.zeros((count, 4)), np.zeros((count, 12))
    confirmation = np.arange(count, dtype=float)[:, None].repeat(16, 1)
    result = module.nested_metrics(original, extension, confirmation, list(map(str, range(count))))
    for value in result.values():
        assert value["selected_minus_random_confirmation_gain"] == 0.
        assert value["discovery_all_near_tied"]
        assert value["decisive_pairs_both_banks"] == 0
        assert value["pair_order_agreement_decisive"] is None
        assert len(value["selected_candidate_ids"]) == count


def test_negative_candidates_and_prefix_reuse_full_chunk_choice():
    original = np.array([[-1.] * 4, [-3.] * 4])
    extension = np.array([[-1.] * 12, [-3.] * 12])
    confirmation = np.array([[-2.] * 16, [-4.] * 16])
    prefix = np.array([[-9.] * 16, [5.] * 16])
    result = module.nested_metrics(original, extension, confirmation, ["a", "b"], prefix_confirmation=prefix)
    assert result["16"]["discovery_all_negative"]
    assert result["16"]["selected_minus_random_confirmation_gain"] == 1.
    assert result["16"]["selected_prefix_confirmation_gain"] == -9.
    assert result["16"]["selected_minus_random_prefix_confirmation_gain"] == -7.


def test_numerical_near_ties_do_not_change_exact_max_selection():
    result = module.nested_metrics(np.array([[1.] * 4, [.99995] * 4]),
                                   np.array([[1.] * 12, [.99995] * 12]),
                                   np.array([[0.] * 16, [10.] * 16]), ["a", "b"])
    assert result["4"]["discovery_all_near_tied"]
    assert result["4"]["selected_candidate_ids"] == ["a"]
    assert result["4"]["selected_confirmation_gain"] == 0.


def test_numerical_replay_discrepancies_are_measured_not_hidden():
    archived = np.array([[1.] * 4, [.5] * 4])
    replayed = np.array([[0.] * 4, [.6] * 4])
    value = module.numerical_control(archived, replayed)
    assert value["max_abs_gain_difference"] == 1.
    assert value["gain_difference_rmse"] > .7
    assert value["exceeds_numerical_tolerance"] and value["exact_max_choice_changed"]
    identical = module.numerical_control(archived, archived)
    assert identical["max_abs_gain_difference"] == 0.
    assert not identical["exceeds_numerical_tolerance"]


def test_invalid_nonfinite_or_incomplete_arrays_fail():
    with pytest.raises(ValueError, match="4/12/16"):
        module.nested_metrics(np.zeros((2, 3)), np.zeros((2, 12)), np.zeros((2, 16)), ["a", "b"])
    with pytest.raises(ValueError, match="finite"):
        module.nested_metrics(np.full((2, 4), np.nan), np.zeros((2, 12)), np.zeros((2, 16)), ["a", "b"])


def test_replay_checks_every_candidate_and_prefix_but_not_timing():
    panel = {"context_id": "context", "reader": "TREE", "base": "base",
             "route_prefix": ["x"], "candidates": [{"candidate_id": "a", "moves": ["m"], "packet": "final"}],
             "construction_costs": {"proposal_seconds": 1.}}
    recorded = {"contexts": [{**panel, "array_prefix": "c0_"}], "exclusions": []}
    replay = {"panels": [deepcopy(panel)], "exclusions": []}
    replay["panels"][0]["construction_costs"]["proposal_seconds"] = 9.
    module.verify_replay(recorded, replay)
    replay["panels"][0]["candidates"][0]["moves"] = ["future_frame"]
    with pytest.raises(ValueError, match="Replayed"):
        module.verify_replay(recorded, replay)


def test_context_results_uses_only_original_discovery_and_completed_packet():
    panel = {"context_id": "ctx", "reader": "TREE", "base": "base", "array_prefix": "c0_",
             "packet_cost": 8, "background_count": 120, "prefix_stratum": 1,
             "candidates": [{"candidate_id": "a", "packet": "ca"}, {"candidate_id": "b", "packet": "cb"}]}
    recorded = {"contexts": [panel]}
    draws = [{"bank": bank, "draw_index": index} for bank, count in (("discovery", 4), (module.EXTENSION, 12), (module.CONFIRMATION, 16))
             for index in range(count)]
    losses = [{**draw, "context_id": key, "expert_full": value, "expert_prefix": value}
              for draw in draws for key, value in (("base", 5.), ("ca", 3.), ("cb", 4.))]
    arrays = {"c0_draw_bank": np.array(["discovery"] * 4 + ["confirmation"] * 4),
              "c0_background_loss": np.array([5.] * 4 + [9999.] * 4),
              "c0_packet_loss": np.array([[3.] * 4 + [-9999.] * 4, [4.] * 4 + [0.] * 4])}
    result = module.context_results(recorded, arrays, losses, draws)
    assert result[0]["comparisons"]["4"]["discovery_mean_gains"] == [2., 1.]
    assert result[0]["numerical_replay"]["max_abs_gain_difference"] == 0.
    assert result[0]["comparisons"]["16"]["selected_minus_random_confirmation_gain"] == .5
    arrays["c0_packet_loss"][:, 4:] *= -1
    assert module.context_results(recorded, arrays, losses, draws) == result


def make_report_fixture(tmp_path):
    states = [state("A", "0"), state("A", "1")]
    manifest = module.seal({"schema": module.SCHEMA, "request": {"workers": 2}, "states": states,
                            "draws": {s["state_id"]: [] for s in states}, "scope": "synthetic CPU diagnostic"})
    values = module.nested_metrics(np.array([[1.] * 4, [0.] * 4]), np.array([[1.] * 12, [0.] * 12]),
                                   np.array([[1.] * 16, [0.] * 16]), ["a", "b"],
                                   prefix_confirmation=np.array([[1.] * 16, [0.] * 16]))
    context = {"reader": "TREE", "context_id": "context", "candidate_ids": ["a", "b"], "comparisons": values}
    for index, s in enumerate(states):
        row = module.seal({"schema": module.SCHEMA, "manifest_sha256": manifest["content_sha256"],
                           "state": s, "draws": [], "contexts": [context]})
        module.atomic_json(tmp_path / "states" / f"{s['state_id']}.json", row)
    return manifest


def test_report_never_calls_unreceipted_or_partial_workers_complete(tmp_path):
    manifest = make_report_fixture(tmp_path)
    result = module.build_report(tmp_path, manifest)
    assert result["status"] == "partial"
    assert result["completed_states"] == 2
    assert result["groups"]["TREE/D4"]["metrics"]["selected_minus_random_confirmation_gain"]["mean"] == .5
    for index, s in enumerate(manifest["states"]):
        receipt = {"schema": module.SCHEMA, "manifest_sha256": manifest["content_sha256"], "worker_index": index,
                   "planned_state_ids": [s["state_id"]], "completed_state_ids": [s["state_id"]],
                   "states": {s["state_id"]: module.file_hash(tmp_path / "states" / f"{s['state_id']}.json")},
                   "status": "complete"}
        module.atomic_json(tmp_path / f"worker_{index}.json", module.seal(receipt))
    assert module.build_report(tmp_path, manifest)["status"] == "complete"
    # A committed receipt is bound to the exact state file bytes, not just its name.
    path = tmp_path / "states" / f"{manifest['states'][0]['state_id']}.json"
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="changed after receipt"):
        module.build_report(tmp_path, manifest)


def test_partial_report_preserves_missing_states_and_empty_groups(tmp_path):
    manifest = make_report_fixture(tmp_path)
    missing = manifest["states"][1]["state_id"]
    (tmp_path / "states" / f"{missing}.json").unlink()
    result = module.build_report(tmp_path, manifest)
    assert result["status"] == "partial" and result["completed_states"] == 1
    assert result["missing_state_ids"] == [missing]
    assert result["groups"]["FLAT/D4"]["contexts"] == 0
    assert result["groups"]["FLAT/D4"]["metrics"]["pair_order_agreement_decisive"]["mean"] is None
    assert "partial" in (tmp_path / "report.md").read_text()


def test_balancing_does_not_count_candidates_or_contexts_as_independent_episodes():
    rows = [{"task": "A", "episode_id": "0", "state_id": "x", "gain": 10.}] * 20
    rows += [{"task": "A", "episode_id": "1", "state_id": "y", "gain": 0.}]
    rows += [{"task": "B", "episode_id": "0", "state_id": "z", "gain": 1.}]
    value = module.balanced_mean(rows, "gain")
    assert value["mean"] == 3.
    assert value["episodes_included"] == 3 and value["contexts_total"] == 22


def test_cli_rejects_bad_worker_and_nonfinite_limits():
    for options in (("--worker-index", "5"), ("--max-hours", "nan"), ("--states", "0")):
        with pytest.raises(SystemExit) as error:
            module.main(["--study", "synthetic.json", "--output", "synthetic", *options])
        assert error.value.code == 2


@pytest.mark.parametrize("callback_supported", [False, True])
def test_frozen_inventory_loader_with_or_without_optional_progress(callback_supported):
    inventory = {"states": {"a": {}, "b": {}}}
    calls, progress = [], []
    def old_loader(path):
        calls.append(path)
        return inventory
    def new_loader(path, *, progress=None):
        calls.append(path)
        progress(1, 2)
        progress(2, 2)
        return inventory
    actual = module.verified_label_inventory(new_loader if callback_supported else old_loader,
                                             "labels", lambda n, total: progress.append((n, total)))
    assert actual is inventory and calls == ["labels"]
    assert progress == ([(1, 2), (2, 2)] if callback_supported else [(2, 2)])
