"""CPU synthetic checks for the independently pinned label-reliability audit."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hpc import utility_jobs
from hpc import utility_label_reliability as launcher


@pytest.fixture
def setup(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    old = repo / "old_runtime"
    current = repo / "current_checkout"
    (old / "src").mkdir(parents=True)
    (old / "src/example.py").write_text("# synthetic scientific runtime\n")
    (old / "hpc").mkdir()
    (old / "hpc/plan.py").write_text("# synthetic administrative runtime\n")
    (old / ".utility-source.json").write_text('{"synthetic": true}')
    source = current / "scripts/check_utility_label_reliability.py"
    source.parent.mkdir(parents=True)
    source.write_text("# synthetic diagnostic script\n")
    root = repo / "runs/pilot"
    (root / "labels").mkdir(parents=True)
    student, teacher = root / "student.pt", root / "teacher.pt"
    student.write_bytes(b"synthetic student")
    teacher.write_bytes(b"synthetic teacher")
    study = {
        "student": {"checkpoint": str(student), "sha256": launcher.sha256(student)},
        "dependencies": {"teacher": str(teacher), "teacher_sha256": launcher.sha256(teacher)},
    }
    study_path = root / "manifest.json"
    study_path.write_text(json.dumps(study))
    identity = root / "labels/identity.json"
    identity.write_text('{"synthetic_fixed_labels": true}')
    pilot = {"study": str(study_path), "code_root": str(old)}
    pilot_path = repo / "hpc/generated/pilot/plan.json"
    pilot_path.parent.mkdir(parents=True)
    pilot_path.write_text(json.dumps(pilot))

    events, calls, allocated = [], [], []
    labels_ready = [True]
    monkeypatch.setattr(launcher, "REPO", current)
    monkeypatch.setattr(launcher, "read_site", lambda _: {
        "STMEM_REPO_ROOT": str(repo), "STMEM_PYTHON": sys.executable,
    })
    monkeypatch.setattr(launcher, "evaluation_study", lambda value: events.append(("study", value)) or study)
    monkeypatch.setattr(launcher, "completed", lambda value, stage: labels_ready[0] and stage == "labels")
    monkeypatch.setattr(launcher, "verify_study_source", lambda *args: events.append(("verify", args)))
    actual_run = subprocess.run

    def run(command, **kwargs):
        calls.append((command, kwargs))
        if command[:2] == ["bash", "-n"]:
            return actual_run(command, **kwargs)
        if command[0] == "sbatch":
            job_id = str(1000 + len(allocated))
            allocated.append(job_id)
            return SimpleNamespace(stdout=job_id + "\n")
        if command[:2] == [sys.executable, "-u"] and "--report-only" in command:
            return SimpleNamespace(returncode=0)
        raise AssertionError(f"Unexpected external command: {command}")

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(utility_jobs, "active_user_job_ids", lambda: set(allocated))
    return SimpleNamespace(
        repo=repo, old=old, source=source, study=study_path, pilot=pilot_path,
        identity=identity, student=student, teacher=teacher,
        events=events, calls=calls, allocated=allocated, labels_ready=labels_ready,
        args=["--name", "reliability", "--pilot-name", "pilot"],
        generated=repo / "hpc/generated/reliability",
    )


def plan_for(setup):
    return launcher.read_json(setup.generated / "plan.json")


def snapshot(root):
    return {str(path.relative_to(root)): (path.read_bytes(), path.stat().st_mtime_ns)
            for path in root.rglob("*") if path.is_file()}


def test_default_dry_run_pins_new_script_to_original_runtime_and_typed_array(setup):
    launcher.main(setup.args)
    plan = plan_for(setup)
    job = launcher.read_json(plan["job"])
    script = Path(job["script"]).read_text()
    diagnostic = Path(plan["diagnostic_script"])
    assert plan["code_root"] == str(setup.old)
    assert diagnostic != setup.source
    assert diagnostic.read_bytes() == setup.source.read_bytes()
    assert diagnostic.parent.name == launcher.sha256(setup.source)
    assert plan["inputs"][str(diagnostic)] == launcher.sha256(setup.source)
    for path in (setup.pilot, setup.study, setup.identity, setup.student, setup.teacher,
                 setup.old / ".utility-source.json", setup.old / "hpc/plan.py"):
        assert plan["inputs"][str(path)] == launcher.sha256(path)
    assert "#SBATCH --gres=gpu:b200:1" in script
    assert "#SBATCH --array=0-3%4" in script
    assert "#SBATCH --partition=aiq" in script
    assert "#SBATCH --cpus-per-task=8" in script and "#SBATCH --mem=64G" in script
    assert "--exclusive" not in script and "WANDB_PROJECT=chronotree-routers" in script
    assert f"cd {setup.old}" in script and f"PYTHONPATH={setup.old / 'src'}" in script
    assert '"${SLURM_ARRAY_TASK_ID:-0}"' in script
    command, = job["commands"]
    assert command[:3] == [sys.executable, "-u", str(diagnostic)]
    assert command[command.index("--study") + 1] == str(setup.study)
    assert command[command.index("--workers") + 1] == "4"
    assert command[command.index("--worker-index") + 1] == "@WORKER@"
    assert command[command.index("--device") + 1] == "cuda:0"
    assert command[command.index("--max-hours") + 1] == "1.8"
    assert setup.events[0][0] == "study"
    assert ("verify", (str(setup.old), str(setup.study))) in setup.events
    assert not setup.allocated
    assert all(command[:2] == ["bash", "-n"] for command, _ in setup.calls)


@pytest.mark.parametrize("option,value", [("--states", "32"), ("--batch-size", "8"),
                                          ("--gpu-type", "h200"), ("--walltime", "03:00:00")])
def test_existing_plan_rejects_changed_explicit_options(setup, option, value):
    launcher.main([*setup.args, "--dry-run"])
    before = (setup.generated / "plan.json").read_bytes()
    with pytest.raises(ValueError, match=f"Immutable {option}"):
        launcher.main([*setup.args, option, value, "--submit"])
    assert (setup.generated / "plan.json").read_bytes() == before
    assert not setup.allocated


def test_resume_reuses_active_allocation_and_resubmits_only_when_inactive(setup, monkeypatch):
    launcher.main([*setup.args, "--states", "32", "--submit"])
    assert setup.allocated == ["1000"]
    with pytest.raises(ValueError, match="already submitted"):
        launcher.main([*setup.args, "--submit"])
    launcher.main([*setup.args, "--submit", "--resume"])
    assert setup.allocated == ["1000"]
    assert plan_for(setup)["launch_options"]["states"] == 32
    monkeypatch.setattr(utility_jobs, "active_user_job_ids", lambda: set())
    launcher.main([*setup.args, "--submit", "--resume"])
    assert setup.allocated == ["1000", "1001"]
    receipt = launcher.read_json(setup.generated / "reliability.submitted.json")
    assert receipt["job_id"] == "1001"


def test_status_is_read_only_before_and_after_preparation(setup, monkeypatch, capsys):
    launcher.main([*setup.args, "--stage", "status"])
    assert json.loads(capsys.readouterr().out)["status"] == "not_prepared"
    assert not setup.generated.exists()
    launcher.main([*setup.args, "--dry-run"])
    capsys.readouterr()
    plan = plan_for(setup)
    output = Path(plan["output"])
    output.mkdir(parents=True)
    (output / "worker_0.json").write_text('{"status":"running","completed":2,"planned":16}')
    before, calls = snapshot(setup.repo), len(setup.calls)
    monkeypatch.setattr(launcher, "validate_plan", lambda *_: pytest.fail("Status hashed inputs"))
    monkeypatch.setattr(launcher, "submit_job", lambda *_args, **_kwargs: pytest.fail("Status contacted Slurm"))
    launcher.main([*setup.args, "--stage", "status"])
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "incomplete"
    assert result["workers"]["0"] == {"status": "running", "completed": 2, "planned": 16}
    assert result["workers"]["1"] == {"status": "not_started"}
    assert snapshot(setup.repo) == before
    assert len(setup.calls) == calls


def test_report_uses_pinned_script_original_cpu_runtime_and_never_submits(setup, monkeypatch):
    launcher.main([*setup.args, "--dry-run"])
    plan = plan_for(setup)
    setup.source.write_text("# a newer checkout must not replace the pinned diagnostic\n")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setenv("STMEM_DATA_ROOT", "/unrelated/data")
    monkeypatch.setenv("RANK", "3")
    launcher.main([*setup.args, "--stage", "report", "--submit"])
    command, options = setup.calls[-1]
    assert command[:3] == [sys.executable, "-u", plan["diagnostic_script"]]
    assert command[-1] == "--report-only" and "--worker-index" not in command
    assert options["cwd"] == str(setup.old) and options["check"] is True
    env = options["env"]
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert env["PYTHONPATH"] == str(setup.old / "src")
    assert env["STMEM_SITE_FILE"] == "/dev/null"
    assert "STMEM_DATA_ROOT" not in env and "RANK" not in env
    assert not setup.allocated


@pytest.mark.parametrize("changed", ["diagnostic_script", "study", "pilot", "identity", "student", "teacher"])
def test_changed_frozen_script_or_dependency_blocks_submission(setup, changed):
    launcher.main([*setup.args, "--dry-run"])
    path = (Path(plan_for(setup)["diagnostic_script"]) if changed == "diagnostic_script"
            else getattr(setup, changed))
    path.write_bytes(b"changed synthetic input")
    with pytest.raises(ValueError, match="Frozen reliability input changed"):
        launcher.main([*setup.args, "--submit"])
    assert not setup.allocated


def test_completed_workers_skip_new_job(setup, capsys):
    launcher.main([*setup.args, "--dry-run"])
    capsys.readouterr()
    plan = plan_for(setup)
    output = Path(plan["output"])
    output.mkdir(parents=True)
    for index in range(plan["launch_options"]["workers"]):
        (output / f"worker_{index}.json").write_text(
            '{"status":"complete","completed":16,"planned":16}')
    launcher.main([*setup.args, "--submit"])
    assert json.loads(capsys.readouterr().out)["status"] == "complete"
    assert not setup.allocated


def test_incomplete_original_labels_prevent_preparation(setup):
    setup.labels_ready[0] = False
    with pytest.raises(ValueError, match="original pilot labels must finish"):
        launcher.main([*setup.args, "--submit"])
    assert not (setup.generated / "plan.json").exists()
    assert not setup.allocated
