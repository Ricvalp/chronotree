"""Small synthetic CPU and Slurm-render diagnostics for the specialist campaign."""

import importlib.util
import json
from pathlib import Path
import shlex
import subprocess

import pytest
import torch
import yaml

from stmem.training.runtime import load_checkpoint
from test_compact_hpc import launcher  # noqa: F401
from test_frozen_feature_cache import cache_input, prepare  # noqa: F401
from test_training_continuation import cpu_training  # noqa: F401


spec = importlib.util.spec_from_file_location("reader_students", Path(__file__).resolve().parents[1] / "hpc/reader_students.py")
reader_students = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader_students)

def test_four_independent_allocations_and_scratch_only_retry(launcher, monkeypatch):  # noqa: F811
    monkeypatch.setattr(reader_students, "inspect_hierarchy", lambda *_: None)
    args = ["--site", str(launcher.site), "--cache-name", "memory_fv_seed0", "--name", "cpu_fixture"]
    reader_students.main(args)
    assert not (launcher.repo / "hpc/generated/cpu_fixture_tree_scratch_b512").exists()
    for arm in reader_students.DEFAULT_ARMS:
        generated = launcher.repo / "hpc/generated" / f"cpu_fixture_{arm}"
        plan = json.loads((generated / "plan.json").read_text())
        reader_students.ready_plan(plan["startup_plan"])
        script = Path(plan["script"])
        subprocess.run(["bash", "-n", script], check=True)
        assert "#SBATCH --time=72:00:00" in script.read_text()
        assert "#SBATCH --gres=gpu:b200:2" in script.read_text()
        assert "--nproc-per-node=2" in script.read_text()
        assert "--exclusive" not in script.read_text()
        assert "--rollout-routers" not in script.read_text()
        assert "--router-fit-labels" not in script.read_text()
        assert "--router-fit-states" not in script.read_text()
        assert "--attention-every 10" in script.read_text()
        cfg = yaml.safe_load(Path(plan["config"]).read_text())
        training = cfg["training"]
        assert training["context_mix"] == {"flat" if arm == "flat_random" else "tree": 1.0}
        assert training["effective_batch"] == launcher.cfg["training"]["effective_batch"] * (
            2 if arm == "tree_scratch" else 1)
        assert training["tree_refinement_candidates"] == (4 if arm == "tree_effect" else 1)
        assert cfg["model"]["budgets"] == [128]
        assert cfg["model"]["visual_features"] == launcher.cfg["model"]["visual_features"]
        assert cfg["model"]["visual_features"]["mode"] == "clip_rn50_layer1"
        assert training["steps"] == training["schedule_steps"] == 200_000
        assert training["checkpoint_steps"] == list(range(10_000, 200_001, 10_000))
        assert training["periodic_rollouts"]["episodes"] == 200 and training["periodic_rollouts"]["every_steps"] == 2000
        assert bool(plan["teacher"]) == (arm != "tree_scratch")
        if arm == "tree_scratch":
            assert "teacher" not in cfg["checkpoints"]
            assert "hierarchy_cache_root" not in training
        assert not (generated / "submitted.json").exists()
    launcher.teacher.unlink()  # Scratch-only render needs no learned weights.
    reader_students.main([*args, "--arms", "tree_scratch", "--resume"])


def test_scratch_b512_has_its_own_run_and_uses_512_for_random_validation(launcher):  # noqa: F811
    from stmem.training.periodic_rollouts import PeriodicRollouts

    launcher.teacher.unlink()
    name = "budget_comparison"
    reader_students.main(["--site", str(launcher.site), "--cache-name", "memory_fv_seed0", "--name", name,
                          "--arms", "tree_scratch_b512", "--scratch-no-recompute", "--dry-run"])
    generated = launcher.repo / "hpc/generated"
    run_name = f"{name}_tree_scratch_b512"
    assert [p.name for p in generated.glob(f"{name}_*")] == [run_name]
    plan = json.loads((generated / run_name / "plan.json").read_text())
    cfg = yaml.safe_load(Path(plan["config"]).read_text())
    assert cfg["tracking"]["name"] == run_name
    assert plan["teacher"] is None and plan["resume"] is None and plan["scratch_no_recompute"]
    assert cfg["training"]["student_initialization"] == "scratch"
    assert cfg["training"]["context_mix"] == {"tree": 1.0}
    assert cfg["model"]["budgets"] == [512] and cfg["model"]["budget"] == 512
    manager = PeriodicRollouts(cfg, plan["output"], None, family="tree")
    manager.pending = 2000
    command = manager._command()
    assert command[command.index("--budget") + 1] == "512"
    assert command[command.index("--packet-selection") + 1] == "random"
    assert command[command.index("--method") + 1] == "TREE"
    assert "--router-checkpoint" not in command


def test_six_fresh_teacher_students_submit_independent_jobs(launcher, monkeypatch):  # noqa: F811
    """Render a real recipe with synthetic dependency receipts and a fake sbatch."""
    monkeypatch.setattr(reader_students, "inspect_hierarchy", lambda *_: None)
    submitted = []
    original = subprocess.check_output

    def fake_sbatch(command, **kwargs):
        if command[:2] != ["sbatch", "--parsable"]:
            return original(command, **kwargs)
        submitted.append(Path(command[-1]))
        return str(100 + len(submitted))

    monkeypatch.setattr(subprocess, "check_output", fake_sbatch)
    h200_site = launcher.site.with_name("h200.env")
    h200_site.write_text(launcher.site.read_text().replace("fixture-account", "h200-account"))
    args = ["--site", str(launcher.site), "--h200-site", str(h200_site), "--cache-name", "memory_fv_seed0"]
    reader_students.main([*args, "--a2a", "--submit"])
    assert [p.parent.name for p in submitted] == [f"a2a_{i:02}" for i in range(1, 7)]
    for i, script in enumerate(submitted, start=1):
        plan = json.loads((script.parent / "plan.json").read_text())
        reader_students.ready_plan(plan["startup_plan"])
        cfg = yaml.safe_load(Path(plan["config"]).read_text())
        training = cfg["training"]
        name = f"a2a_{i:02}"
        budget = 512 if i <= 4 else 128
        gpu, partition, account = ("b200", "aiq", "fixture-account") if i <= 4 else ("h200", "gpuq", "h200-account")
        rendered = script.read_text()
        for directive in (f"job-name={name}", f"gres=gpu:{gpu}:2", f"partition={partition}",
                          "time=36:00:00", f"account={account}"):
            assert f"#SBATCH --{directive}\n" in rendered
        assert "--nproc-per-node=2" in rendered and "--resume " not in rendered
        assert plan["resume"] is None and plan["teacher"] == str(launcher.teacher)
        assert cfg["tracking"]["name"] == name and Path(cfg["paths"]["run_root"]).name == name
        assert cfg["profile"] == f"{gpu}_2gpu"
        assert cfg["model"]["budgets"] == [budget] and cfg["model"]["budget"] == budget
        assert training["context_mix"] == {"tree" if i % 2 else "flat": 1.0}
        assert training["tree_refinement_candidates"] == 1 and training["intermediate_probability"] == 0
        assert training["student_initialization"] == ("teacher" if i <= 2 else "teacher_trainable_tokenizer")
        assert ("hierarchy_cache_root" in training) == (i <= 2)
        assert training["effective_batch"] == launcher.cfg["training"]["effective_batch"]
        assert training["schedule_steps"] == training["steps"] == 200000
        assert training["save_best_loss"] and training["checkpoint_every"] == 10000
        assert training["attention_every"] == 10 and training["log_every"] == 1
        panel = training["periodic_rollouts"]
        assert "router_evaluation" not in panel and panel["episodes"] == 200 and panel["every_steps"] == 2000
        subprocess.run(["bash", "-n", script], check=True)

    # Retry only the failed step-zero allocation, retaining the original receipt chain.
    monkeypatch.setattr(reader_students, "active_user_job_ids", set)
    script = submitted[3]
    original_plan = json.loads((script.parent / "plan.json").read_text())
    assert "--exclude" not in script.read_text()
    reader_students.main([*args, "--arms", "a2a_04", "--resume", "--exclude", "ainode04", "--submit"])
    assert len(submitted) == 7 and submitted[-1] == script
    retry = json.loads((script.parent / "plan.json").read_text())
    assert retry["exclude"] == "ainode04" and "#SBATCH --exclude=ainode04\n" in script.read_text()
    assert retry["resume"] is None and retry["config_sha256"] == original_plan["config_sha256"]
    assert json.loads((script.parent / "submitted.json").read_text())["previous_job_id"] == "104"
    assert retry["startup_plan"] != original_plan["startup_plan"]
    reader_students.ready_plan(retry["startup_plan"])


def test_upgrade_preserves_original_checkpoint_config_and_active_jobs(launcher, monkeypatch):  # noqa: F811
    args = ["--site", str(launcher.site), "--cache-name", "memory_fv_seed0", "--name", "migration",
            "--arms", "tree_scratch"]
    reader_students.main(args)
    generated = launcher.repo / "hpc/generated/migration_tree_scratch"
    cfg_path = generated / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["training"]["attention_every"] = 0
    cfg_path.write_text(yaml.safe_dump(cfg))
    original = cfg_path.read_bytes()
    signature = reader_students.digest([cfg, reader_students._RANDOM_ONLY_SOURCE, None])
    receipt = generated / "submitted.json"
    receipt.write_text(json.dumps({"job_id": "123", "signature": signature}))
    last = Path(json.loads((generated / "plan.json").read_text())["output"]) / "last.pt"
    last.parent.mkdir(parents=True, exist_ok=True)
    last.write_bytes(b"synthetic launcher fixture")
    prior_plan = (generated / "plan.json").read_bytes()
    monkeypatch.setattr(reader_students, "active_user_job_ids", lambda: {"123"})
    upgrade = [*args, "--resume", "--upgrade-monitoring", "--scratch-no-recompute"]
    reader_students.main(upgrade)
    assert (generated / "plan.json").read_bytes() == prior_plan
    monkeypatch.setattr(reader_students, "active_user_job_ids", set)
    reader_students.main(upgrade)
    script = (generated / "train.sbatch").read_text()
    assert "--scratch-no-recompute" in script and "--rollout-routers" not in script
    assert cfg_path.read_bytes() == original
    receipt.write_text(json.dumps({"job_id": "123", "signature": "another-source-or-teacher"}))
    with pytest.raises(SystemExit):
        reader_students.main(upgrade)


@pytest.mark.parametrize("old_source", ["_A2A_ORIGINAL_SOURCE", "_A2A_DIAGNOSTICS_SOURCE", "_A2A_FIXED_SOURCE"])
def test_a2a_recovery_in_isolated_checkout_keeps_original_run(launcher, monkeypatch, tmp_path, capsys, old_source):  # noqa: F811
    args = ["--site", str(launcher.site), "--cache-name", "memory_fv_seed0", "--arms", "a2a_04"]
    monkeypatch.setattr(reader_students, "active_user_job_ids", set)
    original_hash = reader_students.source_hash(launcher.repo)
    monkeypatch.setattr(reader_students, old_source, original_hash)
    monkeypatch.setattr(reader_students.subprocess, "check_output", lambda *_a, **_kw: "701")
    reader_students.main([*args, "--submit"])
    root = launcher.repo / "hpc/generated/a2a_04"
    first = json.loads((root / "plan.json").read_text())
    assert "code_root" not in first
    reader_students.ready_plan(first["startup_plan"])
    # The historic plans enabled all router phases in their immutable config.
    cfg_path = Path(first["config"])
    old_cfg = yaml.safe_load(cfg_path.read_text())
    old_cfg["training"]["periodic_rollouts"]["router_evaluation"] = True
    cfg_path.write_text(yaml.safe_dump(old_cfg, sort_keys=False))
    first["config_sha256"] = reader_students.sha256(cfg_path)
    receipt_file = root / "submitted.json"
    old_receipt = json.loads(receipt_file.read_text())
    receipt_file.write_text(json.dumps({**old_receipt, "signature": reader_students.digest(
        [old_cfg, original_hash, first["teacher_sha256"]])}))
    checkpoint = Path(first["output"]) / "last.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"synthetic resumable checkpoint")

    fixed = tmp_path / "isolated recovery"
    for relative in ("src/stmem/train.py", "hpc/reader_students.py", "hpc/run_job.sh"):
        path = fixed / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# synthetic reviewed fix\n")
    fixed_hash = reader_students.source_hash(fixed)
    monkeypatch.setattr(reader_students, "_RANDOM_MONITOR_SOURCE", fixed_hash)
    retry = [*args, "--resume", "--code-root", str(fixed)]
    with pytest.raises(SystemExit):
        reader_students.main([*retry, "--steps", "12000"])
    # Even a consistently re-sealed teacher is a different experiment.
    originals = {p: p.read_bytes() for p in (launcher.teacher, launcher.selection, launcher.cache_plan)}
    launcher.teacher.write_bytes(b"new selected teacher fixture")
    new_sha = reader_students.sha256(launcher.teacher)
    selection = json.loads(originals[launcher.selection])
    launcher.selection.write_text(json.dumps({**selection, "sha256": new_sha}))
    teacher_plan = json.loads(originals[launcher.cache_plan])
    launcher.cache_plan.write_text(json.dumps({
        **teacher_plan, "checkpoint_sha256": new_sha, "selection_sha256": reader_students.sha256(launcher.selection),
    }))
    with pytest.raises(SystemExit):
        reader_students.main(retry)
    assert "no matching reviewed resume migration" in capsys.readouterr().err
    for path, contents in originals.items():
        path.write_bytes(contents)
    changed = fixed / "src/stmem/train.py"
    changed.write_text("# unreviewed variation\n")
    with pytest.raises(SystemExit):
        reader_students.main(retry)
    changed.write_text("# synthetic reviewed fix\n")
    # A previous allocation can fail during initialization before saving any update.
    checkpoint.unlink()
    reader_students.main(retry)
    assert json.loads((root / "plan.json").read_text())["resume"] is None
    metrics = checkpoint.parent / "metrics.jsonl"
    metrics.write_text('{"step": 1}\n')
    with pytest.raises(SystemExit):
        reader_students.main(retry)
    assert "training artifacts exist" in capsys.readouterr().err
    checkpoint.write_bytes(b"synthetic resumable checkpoint")
    monkeypatch.setattr(reader_students.subprocess, "check_output", lambda *_a, **_kw: "702")
    reader_students.main([*retry, "--submit"])
    plan = json.loads((root / "plan.json").read_text())
    assert plan["previous_source_sha256"] == original_hash and plan["source_sha256"] == fixed_hash
    assert plan["resume"] == str(checkpoint) and plan["code_root"] == str(fixed)
    for key in ("repo", "output", "teacher", "teacher_sha256", "config", "config_sha256", "logs"):
        assert plan[key] == first[key]
    script = Path(plan["script"]).read_text()
    assert f"#SBATCH --chdir='{fixed}'" in script and f"PYTHONPATH='{fixed}/src'" in script
    assert "--resume" in script and json.loads((root / "submitted.json").read_text())["previous_job_id"] == "701"
    reader_students.ready_plan(plan["startup_plan"])
    changed.write_text("# changed during queueing\n")
    with pytest.raises(ValueError, match="source changed"):
        reader_students.ready_plan(plan["startup_plan"])


def test_fresh_frozen_comparison_uses_b200_at_both_budgets(launcher, monkeypatch):  # noqa: F811
    from stmem.training.periodic_rollouts import PeriodicRollouts

    monkeypatch.setattr(reader_students, "inspect_hierarchy", lambda *_: None)
    arms = {"a2a_07": ("tree", 128), "a2a_08": ("flat", 128),
            "a2a_09": ("tree", 512), "a2a_10": ("flat", 512)}
    reader_students.main(["--site", str(launcher.site), "--cache-name", "memory_fv_seed0",
                          "--arms", *arms, "--eval-every", "10000", "--eval-episodes", "200",
                          "--workers-per-rank", "24", "--dry-run"])
    for arm, (family, budget) in arms.items():
        plan = json.loads((launcher.repo / "hpc/generated" / arm / "plan.json").read_text())
        cfg = yaml.safe_load(Path(plan["config"]).read_text())
        assert plan["resume"] is None and plan["teacher"] == str(launcher.teacher)
        assert (plan["job_name"], plan["partition"], plan["gres"]) == (arm, "aiq", "gpu:b200:2")
        assert plan["loader_workers"] == 24 and plan["walltime"] == "36:00:00"
        assert cfg["training"]["student_initialization"] == "teacher" and cfg["model"]["budgets"] == [budget]
        assert cfg["training"]["context_mix"] == {family: 1.0} and cfg["training"]["steps"] == 200000
        assert cfg["training"]["periodic_rollouts"]["every_steps"] == 10000
        panel = PeriodicRollouts(cfg, plan["output"], None, family=family)
        panel.pending = 10000
        command = panel._command()
        assert len(panel.planned) == 200 and command[command.index("--budget") + 1] == str(budget)
        assert command[command.index("--packet-selection") + 1] == "random"


def test_packed_options_preserve_saved_frozen_config_and_pin_manifest(launcher, monkeypatch):  # noqa: F811
    from stmem.data import packed_arrays

    monkeypatch.setattr(reader_students, "inspect_hierarchy", lambda *_: None)
    args = ["--site", str(launcher.site), "--cache-name", "memory_fv_seed0", "--arms", "a2a_01"]
    reader_students.main(args)
    generated = launcher.repo / "hpc/generated/a2a_01"
    cfg = (generated / "config.yaml").read_bytes()
    packed = launcher.repo / "packed"
    packed.mkdir()
    (packed / "manifest.json").write_text('{"synthetic_fixture":true}')
    def validate(leaf, hierarchy, requested):
        assert leaf == launcher.cache_root and requested == packed and hierarchy.is_relative_to(leaf)
    monkeypatch.setattr(packed_arrays, "validate_packed_arrays", validate)
    reader_students.main([*args, "--resume", "--packed-root", str(packed), "--workers-per-rank", "24"])
    plan = json.loads((generated / "plan.json").read_text())
    assert (generated / "config.yaml").read_bytes() == cfg
    script = (generated / "train.sbatch").read_text()
    assert plan["loader_workers"] == 24 and "--loader-workers 24" in script
    assert plan["packed_arrays_root"] == str(packed) and "export STMEM_PACKED_ARRAYS_ROOT=" in script
    reader_students.ready_plan(plan["startup_plan"])
    (packed / "manifest.json").write_text('{"synthetic_fixture":"changed"}')
    with pytest.raises(ValueError, match="Packed-array manifest"):
        reader_students.ready_plan(plan["startup_plan"])
    with pytest.raises(SystemExit):
        reader_students.main([*args[:-1], "a2a_03", "--packed-root", str(packed)])


def test_staging_is_a_live_reader_runtime_option_on_resume(launcher, tmp_path):  # noqa: F811
    args = ["--site", str(launcher.site), "--cache-name", "memory_fv_seed0", "--arms", "a2a_03"]
    reader_students.main(args)
    generated = launcher.repo / "hpc/generated/a2a_03"
    original = json.loads((generated / "plan.json").read_text())
    assert "hpc.staged_training" not in Path(original["script"]).read_text()
    checkpoint = Path(original["output"]) / "last.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"synthetic launcher checkpoint")

    # This directory only needs to exist on the allocated compute node.
    scratch = tmp_path / "compute node scratch"
    reader_students.main([*args, "--resume", "--stage-features", str(scratch)])
    plan = json.loads((generated / "plan.json").read_text())
    reader_students.ready_plan(plan["startup_plan"])
    assert plan["stage_features"] == str(scratch)
    assert plan["config_sha256"] == original["config_sha256"]
    assert plan["resume"] == str(checkpoint)
    script = Path(plan["script"])
    subprocess.run(["bash", "-n", script], check=True)
    argv = shlex.split(next(line for line in script.read_text().splitlines() if line.startswith("exec ")))
    assert Path(argv[1]).name == "run_job.sh" and argv[2] == "$STMEM_STOP_FILE"
    assert argv.index("hpc.staged_training") < argv.index("srun") < argv.index("stmem.train")
    assert argv[argv.index("--scratch-root") + 1] == str(scratch)
    assert argv[argv.index("--resume") + 1] == str(checkpoint)
    assert argv[-2:] == ["--stop-file", "$STMEM_STOP_FILE"]


def test_staging_rejects_mixed_frozen_and_live_arms_before_render(launcher):  # noqa: F811
    with pytest.raises(SystemExit):
        reader_students.main(["--site", str(launcher.site), "--cache-name", "memory_fv_seed0",
                              "--arms", "a2a_03", "a2a_01", "--stage-features", "/tmp"])
    assert not (launcher.repo / "hpc/generated/a2a_03/plan.json").exists()


def test_best_loss_tracks_optimizer_updates_across_resume(cpu_training, cache_input, tmp_path):  # noqa: F811
    # Synthetic pixel descriptors in the real on-disk CLIP sidecar format.
    cfg, _, _, _ = cache_input
    prepare(cache_input)
    cfg["paths"]["run_root"] = str(tmp_path)
    cfg["tracking"].update(enabled=False, scenes={"enabled": False})
    cfg["stage"] = "compact"
    cfg["training"].update(student_initialization="scratch", save_best_loss=True,
                           context_mix={"tree": 1.0}, intermediate_probability=0,
                           steps=3, effective_batch=2, microbatch=2, workers=0,
                           checkpoint_every=10000, checkpoint_steps=[2])
    cfg["model"].update(proprioception_mode="none", condition_on_previous_commands=False,
                        width=16, heads=4, layers=1, text_layers=1)
    directory = tmp_path / "seed0/compact"
    stop = tmp_path / "synthetic.stop"
    stop.touch()
    assert cpu_training.train_policy(cfg, "compact", stop_file=stop, attention_every=0) == 75
    projection = "encoder.visual.feature_projection.1.weight"
    first_projection = load_checkpoint(directory / "last.pt")["model"][projection]
    stop.unlink()
    assert cpu_training.train_policy(cfg, "compact", resume=directory / "last.pt", attention_every=0) == 0
    metrics = [json.loads(row) for row in (directory / "metrics.jsonl").read_text().splitlines()]
    expected = min(metrics, key=lambda row: row["training_action_loss"])
    last = load_checkpoint(directory / "last.pt")
    best = load_checkpoint(directory / "best_loss.pt")
    assert best["step"] == expected["step"] and last["step"] == 3
    assert last["best_training_loss"] == {"step": expected["step"], "loss": expected["training_action_loss"]}
    assert (directory / "step_00000002.pt").is_file()
    assert last["provenance"]["dependencies"] == {}
    assert not torch.equal(first_projection, last["model"][projection])
    assert all(torch.isfinite(t).all() for t in best["model"].values())
