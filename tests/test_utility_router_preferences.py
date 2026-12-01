"""Synthetic CPU invariants for paired fitting; no real policy training."""
from copy import deepcopy
import json

import numpy as np
import pytest
import torch

from stmem.training import utility_router_preferences as module
from stmem.training import utility_routers as fitting
from stmem.training.checkpoints import atomic_json, file_sha256
from test_utility_router_fit import contexts, study, setup_fit as _original_setup_fit


@pytest.fixture
def setup_fit(tmp_path, monkeypatch):
    return _original_setup_fit.__wrapped__(tmp_path, monkeypatch)


def comparison_study(specification, objective):
    specification = deepcopy(specification)
    specification["protocol"]["fit"]["objective"] = objective
    specification["protocol"]["preference_comparison"] = {
        "sampler": module.SAMPLER, "margin": 1e-4,
    }
    return specification


@pytest.fixture
def adoption(tmp_path, monkeypatch):
    from stmem.training import utility_router_study

    original = study()
    original["source"] = {"git": "1" * 40, "source_sha256": "a" * 64}
    original["data_identity"] = {"scope": "synthetic"}
    original["protocol"].update(budget=128, execute_targets=8, flow_steps=8, controller="packet")
    path, receipt, source_receipt = [tmp_path / n for n in ("study.json", "validation.json", "source.json")]
    atomic_json(original, path)
    atomic_json(original["source"], source_receipt)
    atomic_json({"status": "complete", "study_path": str(path), "study_sha256": file_sha256(path),
                 "experiment_id": original["experiment_id"], "source_sha256": original["source"]["source_sha256"],
                 "source_receipt": str(source_receipt), "source_receipt_sha256": file_sha256(source_receipt)}, receipt)
    runtime = {"path": str(receipt), "sha256": file_sha256(receipt),
               "source_sha256": original["source"]["source_sha256"]}
    inventory = {"path": str(tmp_path / "labels"), "identity_sha256": "identity", "dataset_sha256": "dataset",
                 "states": {"synthetic": {"npz_sha256": "data"}}}
    monkeypatch.setattr(module, "_label_inventory", lambda *_: deepcopy(inventory))
    calls = []
    def verify(_path, **kwargs):
        calls.append(kwargs)
        return deepcopy(original)
    monkeypatch.setattr(utility_router_study, "verify_study", verify)
    source = {"git": "2" * 40, "source_sha256": "b" * 64}
    monkeypatch.setattr(module, "source_revision", lambda: source)
    manifest = module.build_manifest(path, original, runtime, source, steps=4, batch=6)
    destination = tmp_path / "comparison.json"
    atomic_json(manifest, destination)
    return destination, manifest, original, receipt, inventory, calls


def test_new_identity_adopts_exact_original_runtime_without_weakening_old_guard(adoption):
    path, manifest, original, _, _, calls = adoption
    assert module.verify_manifest(path) == manifest
    assert calls == [{"verify_source": False, "verify_dependencies": True}]
    assert manifest["study"]["experiment_id"] == original["experiment_id"]
    assert manifest["states"] == original["states"]
    assert manifest["source"] != original["source"]
    baseline = module.objective_study(manifest, "regression")
    preference = module.objective_study(manifest, "preference")
    assert baseline["experiment_id"] == preference["experiment_id"] == manifest["experiment_id"]
    assert baseline["protocol"]["fit"].pop("objective") == "regression"
    assert preference["protocol"]["fit"].pop("objective") == "preference"
    assert baseline == preference
    assert "objective" not in manifest["protocol"]["fit"]


def test_invalid_adoption_receipt_rejected_before_original_source_bypass(adoption):
    path, _, _, receipt, _, calls = adoption
    receipt.write_text("{}")
    with pytest.raises(ValueError, match="receipt changed"):
        module.verify_manifest(path)
    assert calls == []


def test_label_inventory_source_and_fixed_protocol_cannot_change(adoption, monkeypatch):
    path, manifest, _, _, inventory, _ = adoption
    inventory["dataset_sha256"] = "changed"
    with pytest.raises(ValueError, match="protocol changed"):
        module.verify_manifest(path)
    inventory["dataset_sha256"] = "dataset"
    monkeypatch.setattr(module, "source_revision", lambda: {"source_sha256": "changed"})
    with pytest.raises(ValueError, match="source changed"):
        module.verify_manifest(path)
    monkeypatch.setattr(module, "source_revision", lambda: manifest["source"])
    changed = deepcopy(manifest)
    changed["protocol"]["execute_targets"] = 10
    atomic_json(module.seal_manifest(changed), path)
    with pytest.raises(ValueError, match="protocol changed"):
        module.verify_manifest(path)


@pytest.mark.parametrize("changes", [{"batch": 3}, {"batch": 0}, {"steps": 0},
                                    {"margin": float("nan")}, {"seed": -1}])
def test_invalid_comparison_options_rejected(adoption, changes):
    _, manifest, original, _, _, _ = adoption
    with pytest.raises(ValueError):
        module.build_manifest(manifest["study"]["path"], original, manifest["parent_runtime"],
                              manifest["source"], **changes)


def test_original_label_rows_validate_before_new_comparison_adoption(adoption, monkeypatch, tmp_path):
    from stmem.training import utility_router_data
    path, manifest, original, _, _, _ = adoption
    rows = contexts(tmp_path, original)
    for row in rows:
        row.update(dataset_sha256="dataset", label_identity_sha256="identity")
    monkeypatch.setattr(utility_router_data, "load_label_rows", lambda *_: rows)
    adopted, table = module.load_comparison_table(path, "TREE", "preference")
    assert adopted["experiment_id"] == manifest["experiment_id"]
    assert table["label_inventory"] == ["dataset", "identity"]
    assert rows[0]["experiment_id"] == original["experiment_id"]
    rows[0]["experiment_id"] = manifest["experiment_id"]
    with pytest.raises(ValueError, match="experiment/student/reader"):
        module.load_comparison_table(path, "TREE", "preference")


def test_label_binding_rejects_foreign_label_identity(tmp_path, monkeypatch):
    from stmem.training import utility_router_data
    original = study()
    identity = utility_router_data.label_identity(original, 1)
    bound = {"identity": identity, "identity_sha256": "i", "dataset_sha256": "d", "states": {}}
    monkeypatch.setattr(utility_router_data, "labels_identity", lambda *_: bound)
    result = module._label_inventory(tmp_path / "study.json", original)
    assert result["dataset_sha256"] == "d"
    identity["study_id"] = "other"
    with pytest.raises(ValueError, match="original study"):
        module._label_inventory(tmp_path / "study.json", original)


def test_pairs_share_context_and_are_label_blind_with_identical_objective_exposure(setup_fit):
    specification, _, table = setup_fit
    regression = module.PairwiseFit(comparison_study(specification, "regression"), table)
    preference = module.PairwiseFit(comparison_study(specification, "preference"), table)
    original_rng = torch.get_rng_state()
    first = regression.sample(256, 4)
    assert torch.equal(torch.get_rng_state(), original_rng)
    assert torch.equal(first, preference.sample(256, 4))
    assert not torch.equal(first, preference.sample(256, 5))
    groups = {i: g for g in table["groups"] for i in range(g["start"], g["start"] + g["count"])}
    for left, right in first.reshape(-1, 2).tolist():
        assert left != right and groups[left] is groups[right]
        assert groups[left]["partition"] == "fit" and groups[left]["packet_cost"] == 2
    changed = deepcopy(table)
    changed["discovery_packet_gain"][:] = -1
    changed["confirmation_packet_gain"][:] = 1e5
    changed["discovery_first_gain"][:] = -1e5
    altered = module.PairwiseFit(comparison_study(specification, "preference"), changed)
    assert torch.equal(first, altered.sample(256, 4))
    assert altered.metadata["fit_informative_pairs"] == 0


def test_preference_uses_signed_order_retains_negative_pairs_and_ignores_near_ties(setup_fit):
    specification, _, table = setup_fit
    engine = module.PairwiseFit(comparison_study(specification, "preference"), table)
    scores = torch.tensor([1., -1., 100., -100.], requires_grad=True)
    gains = torch.tensor([-.2, -.5, 2e-5, -2e-5])
    loss, metrics, update = engine.loss(scores, gains, scale=100)
    torch.testing.assert_close(loss, F_softplus(torch.tensor(-2.)))
    assert update and metrics["training/informative_pairs"] == 1
    loss.backward()
    assert scores.grad[0] < 0 and scores.grad[1] > 0
    assert scores.grad[2:].abs().sum() == 0
    zeros, _, update = engine.loss(scores, torch.zeros(4), 1.)
    assert zeros.requires_grad and zeros.item() == 0 and not update


def test_actual_training_uses_same_pairs_and_initial_weights_in_both_arms(tmp_path, setup_fit, monkeypatch):
    from stmem.memory import utility_routing
    specification, _, table = setup_fit
    build, sample = utility_routing.build_scorer, module.PairwiseFit.sample
    initial, exposed = [], {name: [] for name in module.OBJECTIVES}
    def build_recorded(*args, **kwargs):
        model = build(*args, **kwargs)
        initial.append(deepcopy(model.state_dict()))
        return model
    def sample_recorded(self, batch, step):
        ids = sample(self, batch, step)
        exposed[self.objective].append(ids.clone())
        return ids
    monkeypatch.setattr(utility_routing, "build_scorer", build_recorded)
    monkeypatch.setattr(module.PairwiseFit, "sample", sample_recorded)
    for objective in module.OBJECTIVES:
        adopted = comparison_study(specification, objective)
        fitting.train("comparison", tmp_path / objective, reader="TREE", target="packet", device="cpu",
                      table_loader=lambda *_: (adopted, table))
    assert len(initial) == 2 and len(exposed["regression"]) == len(exposed["preference"]) == 4
    for key in initial[0]:
        torch.testing.assert_close(initial[0][key], initial[1][key], rtol=0, atol=0)
    for left, right in zip(exposed["regression"], exposed["preference"]):
        assert torch.equal(left, right)


def F_softplus(value):
    return torch.nn.functional.softplus(value)


@pytest.mark.parametrize("objective", module.OBJECTIVES)
def test_paired_resume_and_online_checkpoint_are_exact(tmp_path, setup_fit, objective):
    specification, _, table = setup_fit
    adopted = comparison_study(specification, objective)
    def loader(*_):
        return deepcopy(adopted), deepcopy(table)
    stop = tmp_path / "stop"
    stop.touch()
    out = tmp_path / objective
    assert fitting.train("comparison", out, reader="TREE", target="packet", device="cpu",
                         stop_file=stop, table_loader=loader) == 75
    stop.unlink()
    assert fitting.train("comparison", out, reader="TREE", target="packet", device="cpu",
                         resume=True, table_loader=loader) == 0
    direct = tmp_path / (objective + "_direct")
    assert fitting.train("comparison", direct, reader="TREE", target="packet", device="cpu",
                         table_loader=loader) == 0
    _, resumed = fitting.load_utility_router(out / "last.pt", expected_student_sha256="student-hash")
    _, expected = fitting.load_utility_router(direct / "last.pt", expected_reader="TREE")
    for key in resumed["model"]:
        torch.testing.assert_close(resumed["model"][key], expected["model"][key], rtol=0, atol=0)
    assert resumed["provenance"]["fit_objective"] == objective
    assert resumed["protocol"]["fit"]["objective"] == objective
    assert resumed["step"] == 4
    altered = comparison_study(specification, "preference" if objective == "regression" else "regression")
    with pytest.raises(ValueError, match="identity"):
        fitting.train("comparison", out, reader="TREE", target="packet", device="cpu", resume=True,
                      table_loader=lambda *_: (altered, table))
    resumed["provenance"]["fit_objective"] = "other"
    torch.save(resumed, tmp_path / "corrupt.pt")
    with pytest.raises(ValueError, match="objective"):
        fitting.load_utility_router(tmp_path / "corrupt.pt")


@pytest.mark.parametrize("objective", module.OBJECTIVES)
def test_confirmation_and_development_cannot_change_parameters_scale_or_samples(tmp_path, setup_fit, objective):
    specification, _, table = setup_fit
    adopted = comparison_study(specification, objective)
    def loader(*_):
        return deepcopy(adopted), deepcopy(table)
    first = tmp_path / "original"
    fitting.train("comparison", first, reader="TREE", target="packet", device="cpu", table_loader=loader)
    original = torch.load(first / "last.pt", weights_only=False)
    for name in ("confirmation_packet_gain", "confirmation_first_gain", "confirmation_packet_loss"):
        table[name][:] = np.linspace(-1000, 1000, len(table[name]))
    for name in ("discovery_packet_gain", "discovery_first_gain"):
        table[name][table["development_ids"]] *= -1e7
    second = tmp_path / "changed"
    fitting.train("comparison", second, reader="TREE", target="packet", device="cpu", table_loader=loader)
    changed = torch.load(second / "last.pt", weights_only=False)
    assert original["target_scale"] == changed["target_scale"]
    for key in original["model"]:
        torch.testing.assert_close(original["model"][key], changed["model"][key], rtol=0, atol=0)


def test_all_near_tie_preference_batches_do_not_apply_adamw_decay(tmp_path, setup_fit, monkeypatch):
    from stmem.memory import utility_routing
    specification, _, table = setup_fit
    adopted = comparison_study(specification, "preference")
    table["discovery_packet_gain"][table["fit_ids"]] = -.01
    original_builder, initial = utility_routing.build_scorer, []
    def build(*args, **kwargs):
        model = original_builder(*args, **kwargs)
        initial.append(deepcopy(model.state_dict()))
        return model
    monkeypatch.setattr(utility_routing, "build_scorer", build)
    output = tmp_path / "ties"
    fitting.train("comparison", output, reader="TREE", target="packet", device="cpu",
                  table_loader=lambda *_: (adopted, table))
    saved = torch.load(output / "last.pt", weights_only=False)
    for key in saved["model"]:
        torch.testing.assert_close(saved["model"][key], initial[0][key], rtol=0, atol=0)
    assert saved["optimizer"]["state"] == {}
    assert saved["fit_optimizer_updates"] == 0 and saved["step"] == 4
    logs = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    assert all(row["training/optimizer_update_performed"] == 0 for row in logs if row["step"] > 0)


def test_offline_receipt_checks_exact_choices_and_objective(tmp_path, setup_fit, monkeypatch):
    specification, _, table = setup_fit
    adopted = comparison_study(specification, "preference")
    def loader(*_):
        return adopted, table
    monkeypatch.setattr(module, "load_comparison_table", lambda *_: (adopted, table))
    output = tmp_path / "fit"
    fitting.train("comparison", output, reader="TREE", target="packet", device="cpu", table_loader=loader)
    summary = fitting.evaluate("comparison", output, reader="TREE", target="packet", device="cpu", table_loader=loader)
    assert summary["objective"] == "preference"
    assert summary["final_checkpoint_selection"] == "fixed_step_not_confirmation_best"
    assert "development/discovery_preference_accuracy" in summary["preference_metrics"]
    assert "large_discovery_spread" in summary["development_subgroups"]
    checked = module.completed_fit("comparison", "TREE", "preference", output)
    assert checked["step"] == 4 and checked["objective"] == "preference"
    with pytest.raises(ValueError, match="receipt"):
        module.completed_fit("comparison", "TREE", "regression", output)
    choices = output / "evaluation/choices.json"
    choices.write_text("[]")
    with pytest.raises(ValueError, match="receipt"):
        module.completed_fit("comparison", "TREE", "preference", output)
