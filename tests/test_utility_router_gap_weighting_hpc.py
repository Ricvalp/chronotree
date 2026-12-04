"""Synthetic CPU launcher checks; no scheduler or real policy is contacted."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hpc import utility_router_gap_weighting as launcher
from hpc import utility_router_preferences as comparison
from test_utility_router_preferences_hpc import setup as original_setup, complete_fits


@pytest.fixture
def setup(tmp_path, monkeypatch):
    fixture = original_setup.__wrapped__(tmp_path, monkeypatch)
    comparison.main([*fixture.args, "--steps", "20000", "--dry-run"])
    baseline_path = fixture.repo / "hpc/generated/preference/plan.json"
    baseline = comparison.read_json(baseline_path)
    complete_fits(baseline)
    for fit in baseline["fits"].values():
        root = Path(fit["output"])
        for path in (root / "complete.json", root / "evaluation/summary.json"):
            row = comparison.read_json(path)
            row["completed_steps"] = 20000
            path.write_text(json.dumps(row))
        (root / "evaluation/identity.json").write_text("{}")
    verified = []

    def verified_fits(plan, names=None):
        # Model/receipt validation is exercised by backend integration tests;
        # this launcher fixture isolates job and immutable-input orchestration.
        verified.append((plan["name"], plan["code_root"], names))
        return {name: {"checkpoint": str(Path(fit["output"]) / "last.pt"),
                       "sha256": comparison.sha256(Path(fit["output"]) / "last.pt"),
                       "step": 20000, "reader": fit["reader"], "objective": fit["objective"]}
                for name, fit in plan["fits"].items() if names is None or name in names}

    monkeypatch.setattr(comparison, "verified_fits", verified_fits)
    monkeypatch.setattr(launcher, "read_site", lambda _: {
        "STMEM_REPO_ROOT": str(fixture.repo), "STMEM_PYTHON": sys.executable})
    snapshots = []
    monkeypatch.setattr(launcher, "current_source_snapshot", lambda repo, generated:
                        snapshots.append((repo, generated)) or fixture.repo / "new")
    original_run = subprocess.run

    def run(command, **kwargs):
        if len(command) > 2 and "hpc.utility_router_gap_weighting import report" in command[2]:
            fixture.calls.append((command, kwargs))
            assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
            launcher.report(comparison.read_json(command[-1]))
            return subprocess.CompletedProcess(command, 0)
        return original_run(command, **kwargs)

    monkeypatch.setattr(subprocess, "run", run)
    fixture.baseline = baseline
    fixture.baseline_path = baseline_path
    fixture.baseline_manifest = comparison.read_json(baseline["manifest"])
    fixture.verified = verified
    fixture.snapshots = snapshots
    fixture.args = ["--name", "weighted", "--baseline-name", "preference"]
    fixture.calls.clear()
    return fixture


def plan_for(setup):
    return comparison.read_json(setup.repo / "hpc/generated/weighted/plan.json")


def complete_weighted(plan):
    complete_fits(plan)
    directory = Path(plan["fits"][launcher.FIT]["output"])
    for path in (directory / "complete.json", directory / "evaluation/summary.json"):
        row = comparison.read_json(path)
        row["completed_steps"] = 20000
        path.write_text(json.dumps(row))
    rows_path = directory / "evaluation/choices.json"
    rows = comparison.read_json(rows_path)
    for row in rows:
        row["selected_confirmation_packet_gain"] += .001
    rows_path.write_text(json.dumps(rows))


def test_one_fresh_typed_job_preserves_baseline_budget_labels_and_all_frozen_inputs(setup):
    launcher.main([*setup.args, "--dry-run"])
    plan = plan_for(setup)
    assert set(plan["fits"]) == {"tree_preference"}
    assert setup.verified == [("preference", setup.baseline["code_root"], ["tree_preference"])]
    manifest = comparison.read_json(plan["manifest"])
    launcher.matched_manifests(setup.baseline_manifest, manifest)
    assert manifest["labels"] == setup.baseline_manifest["labels"]
    assert manifest["states"] == setup.baseline_manifest["states"]
    assert manifest["protocol"]["fit"] == setup.baseline_manifest["protocol"]["fit"]
    assert manifest["protocol"]["seed"] == setup.baseline_manifest["protocol"]["seed"]
    assert manifest["protocol"]["preference_comparison"]["pair_weight"] == "capped_gap"
    job = comparison.read_json(plan["fits"][launcher.FIT]["job"])
    script = Path(job["script"]).read_text()
    for literal in ("#SBATCH --gres=gpu:b200:1", "#SBATCH --partition=aiq", "#SBATCH --cpus-per-task=4",
                    "#SBATCH --mem=16G", "#SBATCH --time=04:00:00", "WANDB_PROJECT=chronotree-routers"):
        assert literal in script
    assert "--exclusive" not in script and "#SBATCH --array" not in script
    train, evaluate = job["commands"]
    assert train[train.index("--mode") + 1] == "train" and "--resume" in train
    assert train[train.index("--reader") + 1] == "TREE"
    assert train[train.index("--objective") + 1] == "preference"
    assert evaluate[-1] == "evaluate"
    assert str(setup.baseline_path) in job["inputs"]
    assert plan["baseline_fit"]["checkpoint"] in job["inputs"]
    assert str(setup.labels / "identity.json") in job["inputs"]
    assert not any(command[0] == "sbatch" for command, _ in setup.calls)


def test_alternate_implementation_checkout_keeps_artifacts_in_site_repository(setup):
    alternate = setup.repo.parent / "implementation"
    launcher.main([*setup.args, "--source-repo", str(alternate), "--dry-run"])
    plan = plan_for(setup)
    assert setup.snapshots[0][0] == alternate
    assert plan["source_repo"] == str(alternate)
    assert plan["repo"] == str(setup.repo)
    assert plan["output"] == str(setup.repo / "runs/weighted")
    assert plan["baseline_plan"] == str(setup.baseline_path)
    with pytest.raises(ValueError, match="Immutable --source-repo"):
        launcher.main([*setup.args, "--source-repo", str(setup.repo), "--submit"])


def test_submit_resume_is_single_active_job_and_completed_fit_is_checked_before_skip(setup, monkeypatch):
    launcher.main([*setup.args, "--submit"])
    assert len(setup.allocated) == 1
    monkeypatch.setattr(launcher, "active_user_job_ids", lambda: set(setup.allocated))
    monkeypatch.setattr(launcher, "current_source_snapshot", lambda *_: pytest.fail("Resume changed source"))
    launcher.main([*setup.args, "--submit", "--resume"])
    assert len(setup.allocated) == 1
    complete_weighted(plan_for(setup))
    launcher.main([*setup.args, "--submit", "--resume"])
    assert len(setup.allocated) == 1
    assert any(name == "weighted" for name, _, _ in setup.verified)


def test_status_is_read_only_and_report_requires_completed_weighted_eval(setup, monkeypatch):
    launcher.main([*setup.args, "--stage", "status"])
    assert not (setup.repo / "hpc/generated/weighted").exists()
    assert setup.verified == [] and setup.snapshots == []
    launcher.main([*setup.args, "--dry-run"])
    with pytest.raises(ValueError, match="must complete"):
        launcher.main([*setup.args, "--stage", "report"])
    with monkeypatch.context() as patch:
        patch.setattr(launcher, "validate_plan", lambda *_: pytest.fail("Status performed validation"))
        launcher.main([*setup.args, "--stage", "status"])


@pytest.mark.parametrize("field", ["seed", "batch", "margin", "labels", "gap_cap"])
def test_matched_manifest_check_rejects_scientific_confounds(setup, field):
    launcher.main([*setup.args, "--dry-run"])
    altered = deepcopy(comparison.read_json(plan_for(setup)["manifest"]))
    if field == "seed":
        altered["protocol"]["seed"] += 1
    elif field == "batch":
        altered["protocol"]["fit"]["batch"] *= 2
    elif field == "margin":
        altered["protocol"]["preference_comparison"]["margin"] *= 10
    elif field == "labels":
        altered["labels"]["dataset_sha256"] = "foreign"
    else:
        altered["protocol"]["preference_comparison"]["gap_weighting"]["max_weight"] = 10.
    with pytest.raises(ValueError):
        launcher.matched_manifests(setup.baseline_manifest, altered)


@pytest.mark.parametrize("artifact", ["baseline_plan", "checkpoint", "choices", "labels"])
def test_changed_baseline_artifacts_block_submission(setup, artifact):
    launcher.main([*setup.args, "--dry-run"])
    plan = plan_for(setup)
    path = {
        "baseline_plan": setup.baseline_path,
        "checkpoint": Path(plan["baseline_fit"]["checkpoint"]),
        "choices": Path(setup.baseline["fits"][launcher.FIT]["output"]) / "evaluation/choices.json",
        "labels": setup.labels / "identity.json",
    }[artifact]
    path.write_text('{"changed": true}')
    with pytest.raises(ValueError, match="changed"):
        launcher.main([*setup.args, "--submit"])
    assert not setup.allocated


def test_report_pairs_every_context_and_baseline_frozen_endpoint(setup):
    launcher.main([*setup.args, "--dry-run"])
    plan = plan_for(setup)
    complete_weighted(plan)
    launcher.main([*setup.args, "--stage", "report"])
    summary = comparison.read_json(Path(plan["output"]) / "summary.json")
    assert summary["weighted_minus_baseline_packet_gain"]["mean"] == pytest.approx(.001)
    assert summary["baseline_fit"] == plan["baseline_fit"]
    assert "not closed-loop" in summary["scope"]
    rows = Path(plan["fits"][launcher.FIT]["output"]) / "evaluation/choices.json"
    rows.write_text("[]")
    with pytest.raises(ValueError, match="contexts differ"):
        launcher.report(plan)


def test_incomplete_or_wrong_baseline_is_rejected_before_rendering(setup, monkeypatch):
    monkeypatch.setattr(comparison, "verified_fits", lambda *_:
                        {launcher.FIT: {"step": 10000}})
    with pytest.raises(ValueError, match="completed unweighted 20k"):
        launcher.main([*setup.args, "--dry-run"])
    assert setup.snapshots == []
    assert not (setup.repo / "runs/weighted/manifest.json").exists()
