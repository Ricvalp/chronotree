"""Synthetic CPU launcher invariants; no simulator, GPU or scheduler is used."""
import json
from pathlib import Path
import shutil
import shlex
import subprocess
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hpc import router_ppo as launcher
from hpc.plan import source_hash
from stmem.config import digest


@pytest.fixture
def setup(tmp_path, monkeypatch):
    repo = tmp_path / "site_repo"
    source = tmp_path / "implementation"
    runtime = tmp_path / "source_export"
    (runtime / "src").mkdir(parents=True)
    (runtime / "src/example.py").write_text("# synthetic runtime\n")
    (runtime / "hpc").mkdir()
    (runtime / "hpc/plan.py").write_text("# synthetic guard\n")
    shutil.copyfile(Path(launcher.__file__).parent / "run_job.sh", runtime / "hpc/run_job.sh")
    source_info = {"git": "1" * 40, "source_sha256": source_hash(runtime)}
    (runtime / ".utility-source.json").write_text(json.dumps(source_info))
    inputs = repo / "inputs"
    inputs.mkdir(parents=True)
    paths = {key: inputs / name for key, name in (
        ("checkpoint", "student.pt"), ("router_checkpoint", "router.pt"),
        ("study_manifest", "study.json"), ("config", "config.json"))}
    for key in ("checkpoint", "router_checkpoint"):
        paths[key].write_bytes(f"synthetic {key}".encode())
    paths["study_manifest"].write_text('{"training_pool": ["synthetic_train_only"]}')
    paths["config"].write_text(json.dumps({
        "paths": {"data_root": "old-data", "cache_root": "old-cache", "run_root": "old-run"},
        "tracking": {"mode": "online"}, "data": {"synthetic": True},
    }))
    site = {"STMEM_REPO_ROOT": str(repo), "STMEM_PYTHON": sys.executable,
            "STMEM_DATA_ROOT": str(repo / "data"), "STMEM_CACHE_ROOT": str(repo / "cache"),
            "STMEM_RUN_ROOT": "/unused/teacher-run", "WANDB_PROJECT": "chronotree",
            "STMEM_ACCOUNT": "account", "STMEM_QOS": "quota", "STMEM_ACTIVATE": str(repo / "modules.sh")}
    snapshots, prepared = [], []
    monkeypatch.setattr(launcher, "read_site", lambda _: site)
    monkeypatch.setattr(launcher, "current_source_snapshot", lambda root, generated:
                        snapshots.append((root, generated)) or runtime)
    monkeypatch.setattr(launcher, "verify_study_source", lambda *_: source_info)

    def prepare(checkpoint, router, study, cfg, output, *, options, source):
        prepared.append({"checkpoint": checkpoint, "router": router, "study": study,
                         "config": cfg, "options": options, "source": source})
        frozen = output / "frozen"
        frozen.mkdir(parents=True)
        shutil.copyfile(checkpoint, frozen / "student.pt")
        shutil.copyfile(router, frozen / "initial_router.pt")
        (frozen / "policy_config.json").write_text(json.dumps(cfg))
        body = {"source": source, "options": options, "scope": "synthetic training pool"}
        body["experiment_id"] = digest(body)
        (output / "manifest.json").write_text(json.dumps(body))
        return body

    monkeypatch.setitem(sys.modules, "stmem.training.router_ppo_manifest", SimpleNamespace(prepare_manifest=prepare))
    calls, allocated, fail = [], [], []
    actual_run = subprocess.run

    def run(command, **kwargs):
        calls.append(command)
        if command[:2] == ["bash", "-n"]:
            return actual_run(command, **kwargs)
        if command[0] == "sbatch":
            if fail and fail.pop(0):
                raise subprocess.CalledProcessError(1, command, stderr="synthetic scheduler failure")
            job_id = str(1000 + len(allocated))
            allocated.append(job_id)
            return SimpleNamespace(stdout=job_id + "\n")
        raise AssertionError(command)

    monkeypatch.setattr(subprocess, "run", run)
    args = ["--name", "ppo", "--source-repo", str(source)]
    for key, path in paths.items():
        args += ["--" + key.replace("_", "-"), str(path)]
    return SimpleNamespace(repo=repo, source=source, runtime=runtime, site=site, paths=paths,
                           snapshots=snapshots, prepared=prepared, calls=calls, allocated=allocated,
                           fail=fail, args=args)


def plan_for(setup):
    return launcher.read_json(setup.repo / "hpc/generated/ppo/plan.json")


def mark_complete(plan, *, updates=None):
    output = Path(plan["output"])
    checkpoint = output / "last.pt"
    checkpoint.write_bytes(b"synthetic trained actor and critic")
    receipt = {"status": "complete", "experiment_id": plan["experiment_id"],
               "updates_completed": updates if updates is not None else plan["options"]["updates"],
               "planned_updates": plan["options"]["updates"], "checkpoint": "last.pt",
               "checkpoint_sha256": launcher.sha256(checkpoint)}
    (output / "complete.json").write_text(json.dumps(receipt))


def test_dry_run_renders_one_multigpu_train_only_job_with_pinned_inputs(setup):
    launcher.main([*setup.args, "--dry-run"])
    plan = plan_for(setup)
    assert plan["job_count"] == 1 and plan["planned_training_episodes"] == 512
    assert plan["resources"]["gpus"] == 4 and plan["resources"]["slurm_tasks"] == 1
    assert plan["options"]["actor_workers"] == 8 and plan["options"]["episodes_per_update"] == 32
    assert setup.snapshots[0][0] == setup.source
    assert setup.prepared[0]["config"]["paths"] == {
        "data_root": str(setup.repo / "data"), "cache_root": str(setup.repo / "cache"),
        "run_root": str(setup.repo / "runs/ppo"),
    }
    assert setup.prepared[0]["config"]["tracking"]["project"] == "chronotree-routers"
    assert "--resume" in plan["command"]
    script = Path(plan["script"]).read_text()
    for line in ("#SBATCH --gres=gpu:b200:4", "#SBATCH --partition=aiq", "#SBATCH --cpus-per-task=64",
                 "#SBATCH --mem=128G", "#SBATCH --time=06:00:00", "#SBATCH --nodes=1", "#SBATCH --ntasks=1",
                 "#SBATCH --signal=B:USR1@180", "#SBATCH --account=account", "#SBATCH --qos=quota",
                 "WANDB_PROJECT=chronotree-routers", "PYTHONFAULTHANDLER=1"):
        assert line in script
    assert "--exclusive" not in script and "torch.distributed.run" not in script
    assert "srun --ntasks=1" in script and '"${SLURM_JOB_ID:-local_$$}.stop"' in script
    assert "--cpus-per-task=64 --cpu-bind=cores --gpu-bind=none" in script
    assert '--stop-file "$STMEM_STOP_FILE"' in script
    guard = next(shlex.split(line) for line in script.splitlines() if "PPO source changed" in line)
    assert "source_hash(Path(p['code_root']))" in guard[2]
    assert str(setup.paths["checkpoint"]) in plan["inputs"]
    assert str(Path(plan["output"]) / "frozen/initial_router.pt") in plan["inputs"]
    assert not setup.allocated


def test_submit_resume_preserves_active_allocation_and_does_not_prepare_again(setup, monkeypatch):
    launcher.main([*setup.args, "--submit"])
    assert len(setup.allocated) == 1
    monkeypatch.setattr(launcher, "active_user_job_ids", lambda: set(setup.allocated))
    monkeypatch.setattr(launcher, "current_source_snapshot", lambda *_: pytest.fail("Resume exported new source"))
    launcher.main([*setup.args, "--resume", "--submit"])
    assert len(setup.prepared) == 1 and len(setup.allocated) == 1
    monkeypatch.setattr(launcher, "active_user_job_ids", lambda: set())
    launcher.main([*setup.args, "--resume", "--submit"])
    assert len(setup.allocated) == 2
    assert plan_for(setup)["options"]["seed"] == 20261204


def test_failed_scheduler_submission_can_retry_without_mutating_identity(setup):
    setup.fail[:] = [True]
    with pytest.raises(subprocess.CalledProcessError):
        launcher.main([*setup.args, "--submit"])
    first = plan_for(setup)
    launcher.main([*setup.args, "--submit"])
    assert plan_for(setup) == first and len(setup.allocated) == 1


def test_completed_exact_checkpoint_is_skipped_but_corruption_is_rejected(setup):
    launcher.main([*setup.args, "--dry-run"])
    plan = plan_for(setup)
    mark_complete(plan)
    launcher.main([*setup.args, "--submit"])
    assert not setup.allocated
    (Path(plan["output"]) / "last.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Completed PPO checkpoint changed"):
        launcher.main([*setup.args, "--submit"])
    mark_complete(plan, updates=15)
    with pytest.raises(ValueError, match="fixed training budget"):
        launcher.main([*setup.args, "--submit"])


def test_status_is_read_only_without_preparation_or_source_validation(setup, monkeypatch):
    launcher.main([*setup.args, "--stage", "status"])
    assert not (setup.repo / "hpc/generated/ppo").exists()
    assert not setup.prepared and not setup.snapshots and not setup.calls
    launcher.main([*setup.args, "--dry-run"])
    with monkeypatch.context() as patch:
        patch.setattr(launcher, "validate_plan", lambda *_: pytest.fail("Status performed source/input checks"))
        launcher.main([*setup.args, "--stage", "status"])


def test_status_reads_small_round_metrics_and_collection_progress_without_claiming_running(setup):
    launcher.main([*setup.args, "--dry-run"])
    plan = plan_for(setup)
    output = Path(plan["output"])
    (output / "metrics").mkdir()
    (output / "metrics/update_00000003.json").write_text(json.dumps({"ppo/update": 3}))
    (output / "progress.json").write_text(json.dumps({
        "event": "ppo_collection_progress", "update": 4, "completed": 7, "planned": 32, "seconds": 42.5}))
    progress = launcher.status(plan)
    assert progress["updates_completed"] == 3 and progress["status"] == "not_completed"
    assert progress["last_collection_progress"] == {"update": 4, "completed": 7, "planned": 32, "seconds": 42.5}
    assert not progress["partial_receipt_stale"] and not setup.allocated
    (output / "partial.json").write_text(json.dumps({
        "status": "checkpointed_partial", "experiment_id": plan["experiment_id"], "updates_completed": 1}))
    progress = launcher.status(plan)
    assert progress["updates_completed"] == 3 and progress["status"] == "incomplete"
    assert progress["partial_receipt_stale"]
    mark_complete(plan)
    progress = launcher.status(plan)
    assert progress["updates_completed"] == 16 and progress["status"] == "complete"
    assert not progress["partial_receipt_stale"]


def test_status_rejects_out_of_budget_or_mislabeled_metric_update(setup):
    launcher.main([*setup.args, "--dry-run"])
    plan = plan_for(setup)
    directory = Path(plan["output"]) / "metrics"
    directory.mkdir()
    path = directory / "update_00000003.json"
    path.write_text(json.dumps({"ppo/update": 17}))
    with pytest.raises(ValueError, match="outside"):
        launcher.status(plan)
    path.write_text(json.dumps({"ppo/update": 2}))
    with pytest.raises(ValueError, match="disagree"):
        launcher.status(plan)


@pytest.mark.parametrize("option,value", [
    ("--updates", "32"), ("--episodes-per-update", "16"), ("--seed", "1"),
    ("--reader", "FLAT"), ("--gpus", "2"), ("--workers-per-gpu", "1"),
    ("--source-repo", "/another/source"),
])
def test_scientific_and_runtime_assignment_changes_require_new_name(setup, option, value):
    launcher.main([*setup.args, "--dry-run"])
    with pytest.raises(ValueError, match="Immutable"):
        launcher.main([*setup.args, option, value, "--submit"])
    assert not setup.allocated


@pytest.mark.parametrize("artifact", ["checkpoint", "router_checkpoint", "study_manifest", "config", "frozen"])
def test_changed_frozen_inputs_fail_before_submission(setup, artifact):
    launcher.main([*setup.args, "--dry-run"])
    plan = plan_for(setup)
    path = (Path(plan["output"]) / "frozen/student.pt") if artifact == "frozen" else setup.paths[artifact]
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Frozen PPO inputs changed"):
        launcher.main([*setup.args, "--submit"])
    assert not setup.allocated


def test_exclusion_is_literal_and_cpu_limits_are_checked(setup):
    with pytest.raises(SystemExit):
        launcher.main([*setup.args, "--cpus", "4", "--dry-run"])
    with pytest.raises(ValueError, match="exclude"):
        launcher.main([*setup.args, "--exclude", "ainode01;bad", "--dry-run"])
    launcher.main([*setup.args, "--exclude", "ainode02,ainode06", "--dry-run"])
    script = Path(plan_for(setup)["script"]).read_text()
    assert "#SBATCH --exclude=ainode02,ainode06" in script


def test_disabled_tracking_is_not_silently_accepted(setup):
    setup.site["WANDB_MODE"] = "disabled"
    with pytest.raises(ValueError, match="W&B tracking"):
        launcher.main([*setup.args, "--dry-run"])
    assert not setup.prepared and not setup.allocated
