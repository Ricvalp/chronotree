"""CPU synthetic checks for independently submitted matched preference fits."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hpc import utility_router_preferences as launcher
from stmem.training import utility_router_preferences as backend


@pytest.fixture
def setup(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    old, new = repo / "old", repo / "new"
    old_source = {"git": "a" * 40, "source_sha256": "b" * 64}
    for root in (old, new):
        (root / "src").mkdir(parents=True)
        (root / "src/example.py").write_text("# synthetic runtime\n")
        (root / "hpc").mkdir()
        (root / "hpc/plan.py").write_text("# administrative fixture\n")
        (root / ".utility-source.json").write_text(json.dumps(old_source))
    pilot_root = repo / "runs/pilot"
    (pilot_root / "labels").mkdir(parents=True)
    student, teacher = (pilot_root / name for name in ("student.pt", "teacher.pt"))
    student.write_bytes(b"synthetic student")
    teacher.write_bytes(b"synthetic teacher")
    parent_path = repo / "parent.json"
    parent_path.write_text("{}")
    study = {"experiment_id": "synthetic-pilot", "source": old_source, "configuration": {},
             "data_identity": "data", "states": [],
             "student": {"name": "S_STD", "step": 95000, "checkpoint": str(student), "sha256": launcher.sha256(student)},
             "dependencies": {"teacher": str(teacher), "teacher_sha256": launcher.sha256(teacher)},
             "parent_manifest": str(parent_path), "parent_manifest_sha256": launcher.sha256(parent_path),
             "protocol": {"budget": 128, "execute_targets": 8, "flow_steps": 8, "seed": 19,
                          "controller": "packet", "fit": {"steps": 5000}}}
    study_path = pilot_root / "manifest.json"
    study_path.write_text(json.dumps(study))
    (pilot_root / "labels/identity.json").write_text('{"fixed_labels": true}')
    (pilot_root / "labels/worker_0.json").write_text('{"status": "complete"}')
    pilot_path = repo / "hpc/generated/pilot/plan.json"
    pilot_path.parent.mkdir(parents=True)
    pilot = {"study": str(study_path), "code_root": str(old)}
    pilot_path.write_text(json.dumps(pilot))
    events = []
    monkeypatch.setattr(launcher, "read_site", lambda _: {"STMEM_REPO_ROOT": str(repo), "STMEM_PYTHON": sys.executable})
    monkeypatch.setattr(launcher, "evaluation_study", lambda value: events.append("old_runtime_verified") or study)
    monkeypatch.setattr(launcher, "current_source_snapshot", lambda *_: new)
    monkeypatch.setattr(launcher, "verify_study_source", lambda *_: {})
    monkeypatch.setattr(backend, "_label_inventory", lambda *_: {"path": str(pilot_root / "labels"),
                        "identity_sha256": "fixed_identity", "dataset_sha256": "fixed_dataset", "states": []})
    calls, actual = [], subprocess.run
    allocated, failed = [], []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        if command[:2] == ["bash", "-n"]:
            return actual(command, **kwargs)
        if command[0] == "sbatch":
            if failed and failed.pop(0):
                raise subprocess.CalledProcessError(1, command, stderr="synthetic scheduler failure")
            job_id = str(1000 + len(allocated))
            allocated.append(job_id)
            return SimpleNamespace(stdout=job_id + "\n")
        if "completed_fit" in command[2]:
            assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
            entries = json.loads(command[-1])
            return SimpleNamespace(stdout=json.dumps({name: {"checkpoint": str(Path(value["output"]) / "last.pt"),
                        "sha256": "verified", "reader": value["reader"], "objective": value["objective"]}
                        for name, value in entries.items()}))
        if "hpc.utility_router_preferences import report" in command[2]:
            assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
            launcher.report(launcher.read_json(command[-1]))
            return SimpleNamespace(returncode=0)
        raise AssertionError(command)

    monkeypatch.setattr(subprocess, "run", run)
    return SimpleNamespace(repo=repo, pilot=pilot, study=study, labels=pilot_root / "labels", student=student,
                           calls=calls, events=events, allocated=allocated, fail=failed,
                           args=["--name", "preference", "--pilot-name", "pilot"])


def plan_for(setup):
    return launcher.read_json(setup.repo / "hpc/generated/preference/plan.json")


def complete_fits(plan):
    for name, fit in plan["fits"].items():
        root = Path(fit["output"])
        (root / "evaluation").mkdir(parents=True)
        (root / "last.pt").write_bytes(b"synthetic endpoint")
        receipt = {"status": "complete", "experiment_id": plan["experiment_id"], "completed_steps": 5000}
        (root / "complete.json").write_text(json.dumps(receipt))
        (root / "evaluation/summary.json").write_text(json.dumps(receipt))
        rows = [{"task": "T", "episode_id": f"episode_{i}", "state_id": f"s{i}", "context_id": f"c{i}",
                 "selected_confirmation_packet_gain": .002 if fit["objective"] == "preference" else .001}
                for i in range(2)]
        (root / "evaluation/choices.json").write_text(json.dumps(rows))


def test_dry_run_adopts_original_labels_and_renders_four_typed_jobs(setup):
    launcher.main([*setup.args, "--dry-run"])
    plan = plan_for(setup)
    assert setup.events == ["old_runtime_verified"]
    assert len(plan["fits"]) == 4
    manifest = launcher.read_json(plan["manifest"])
    assert manifest["labels"]["dataset_sha256"] == "fixed_dataset"
    assert manifest["study"]["experiment_id"] == setup.study["experiment_id"]
    for name, fit in plan["fits"].items():
        job = launcher.read_json(fit["job"])
        script = Path(job["script"]).read_text()
        assert "#SBATCH --gres=gpu:b200:1" in script
        assert "#SBATCH --partition=aiq" in script
        assert "#SBATCH --cpus-per-task=4" in script and "#SBATCH --mem=16G" in script
        assert "--exclusive" not in script and "WANDB_PROJECT=chronotree-routers" in script
        assert "set -euo pipefail" in script
        train, evaluate = job["commands"]
        assert train[train.index("--mode") + 1] == "train" and "--resume" in train
        assert train[-1] == "1.8" and evaluate[-1] == "evaluate"
        assert train[train.index("--objective") + 1] == fit["objective"]
        assert str(setup.labels / "identity.json") in job["inputs"]
        assert str(setup.student) in job["inputs"]
    assert not any(command[0] == "sbatch" for command, _ in setup.calls)


def test_submit_resume_reuses_active_jobs_and_immutable_inputs(setup, monkeypatch):
    launcher.main([*setup.args, "--submit"])
    assert len(setup.allocated) == 4
    monkeypatch.setattr(launcher, "active_user_job_ids", lambda: set(setup.allocated))
    monkeypatch.setattr(launcher, "current_source_snapshot", lambda *_: pytest.fail("Resume changed source"))
    launcher.main([*setup.args, "--submit", "--resume"])
    assert len(setup.allocated) == 4
    with pytest.raises(ValueError, match="Immutable --steps"):
        launcher.main([*setup.args, "--steps", "10000", "--submit"])
    (setup.labels / "identity.json").write_text('{"changed": true}')
    with pytest.raises(ValueError, match="Frozen preference comparison input"):
        launcher.main([*setup.args, "--submit", "--resume"])


def test_partial_scheduler_failure_propagates_and_does_not_duplicate_first_job(setup, monkeypatch):
    setup.fail[:] = [False, True]
    with pytest.raises(subprocess.CalledProcessError):
        launcher.main([*setup.args, "--submit"])
    assert len(setup.allocated) == 1
    monkeypatch.setattr(launcher, "active_user_job_ids", lambda: set(setup.allocated))
    launcher.main([*setup.args, "--submit", "--resume"])
    assert len(setup.allocated) == 4


def test_status_is_read_only_and_complete_jobs_are_validated_before_skipping(setup, monkeypatch):
    launcher.main([*setup.args, "--stage", "status"])
    assert not (setup.repo / "hpc/generated/preference").exists()
    launcher.main([*setup.args, "--dry-run"])
    plan = plan_for(setup)
    complete_fits(plan)
    with monkeypatch.context() as patch:
        patch.setattr(launcher, "validate_plan", lambda *_: pytest.fail("Status validated inputs"))
        launcher.main([*setup.args, "--stage", "status"])
    launcher.main([*setup.args, "--submit"])
    assert not setup.allocated
    assert any("completed_fit" in command[2] for command, _ in setup.calls if len(command) > 2)


def test_report_pairs_the_same_contexts_and_runs_only_when_all_four_finish(setup):
    launcher.main([*setup.args, "--dry-run"])
    with pytest.raises(ValueError, match="All four fits"):
        launcher.main([*setup.args, "--stage", "report"])
    plan = plan_for(setup)
    complete_fits(plan)
    launcher.main([*setup.args, "--stage", "report"])
    result = launcher.read_json(Path(plan["output"]) / "summary.json")
    assert result["preference_minus_regression_packet_gain"]["flat"]["mean"] == pytest.approx(.001)
    assert result["preference_minus_regression_packet_gain"]["tree"]["mean"] == pytest.approx(.001)
    rows = Path(plan["fits"]["flat_preference"]["output"]) / "evaluation/choices.json"
    rows.write_text("[]")
    with pytest.raises(ValueError, match="contexts differ"):
        launcher.report(plan)


def test_invalid_adoption_receipt_does_not_allow_source_guard_bypass(setup):
    launcher.main([*setup.args, "--dry-run"])
    plan = plan_for(setup)
    assert Path(plan["manifest"]).is_file()
    validation = setup.repo / "hpc/generated/preference/original_runtime_validation.json"
    validation.write_text('{"status": "failed"}')
    with pytest.raises(ValueError, match="Frozen preference comparison input"):
        launcher.main([*setup.args, "--submit"])
    assert not any(command[0] == "sbatch" for command, _ in setup.calls)
