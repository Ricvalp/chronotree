"""Synthetic CPU preflight contracts; no real alignment, weights or GPU use.

Tiny checkpoint fixtures deliberately exercise the production configuration
checks. They are never policies suitable for simulator training. Only the
external study verifier is stubbed: snapshotting, policy/router compatibility,
alignment schema, train-pool checks and the PPO manifest seals run unchanged.
"""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from stmem.config import load_config
from stmem.data.alignment import BENCHMARK_REVISION, SIMULATOR_REVISION
from stmem.data.download import REVISION
from stmem.memory.utility_routing import build_scorer, feature_spec
from stmem.training import router_ppo_manifest as module
from stmem.training import utility_router_study
from stmem.training.checkpoints import file_sha256
from stmem.training.runtime import load_checkpoint
from stmem.training.utility_router_preferences import SAMPLER
from stmem.training.utility_routers import CHECKPOINT_SCHEMA


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    # Config says non-debug only so the real production preflight can be tested;
    # both checkpoint model payload and alignment are synthetic unit fixtures.
    for key in ("STMEM_DATA_ROOT", "STMEM_CACHE_ROOT", "STMEM_RUN_ROOT"):
        monkeypatch.delenv(key, raising=False)
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs/teacher_fv_no_prop_10hz.yaml")
    cfg.update(stage="compact", reader="tree", test_scope="synthetic_cpu_contract_fixture")
    cfg["model"].update(width=8, heads=2, visual_features={"mode": "xyzrgb"}, execute=4)
    cfg["data"]["tasks"] = ["BinFill", "PickXtimes"]
    cfg["paths"] = {key: str(tmp_path / key) for key in ("data_root", "cache_root", "run_root")}
    data = Path(cfg["paths"]["data_root"])
    data.mkdir()
    alignment = data / "alignment.json"
    alignment.write_text(json.dumps({
        "verified": True, "dataset_revision": REVISION,
        "benchmark_revision": BENCHMARK_REVISION, "simulator_revision": SIMULATOR_REVISION,
        "convention": "post_action_v1", "test_scope": "synthetic_cpu_contract_fixture",
    }))
    student_path, router_path = tmp_path / "student.pt", tmp_path / "router16k.pt"
    torch.save({"stage": "compact", "step": 95000, "config": deepcopy(cfg),
                "model": {"synthetic_placeholder": torch.zeros(1)}}, student_path)
    student_sha, teacher_sha = file_sha256(student_path), "a" * 64
    protocol = {
        "fit_states": 16384, "budget": 128, "execute_targets": 8, "flow_steps": 8,
        "key_width": 4, "candidate_limit": 8, "packet_max_cost": 8,
        "fit": {"steps": 20000, "batch": 256, "objective": "regression"},
        "preference_comparison": {"sampler": SAMPLER, "margin": 1e-4},
    }
    spec = feature_spec(8)
    router = {
        "schema": CHECKPOINT_SCHEMA, "stage": "router", "step": 20000,
        "config": deepcopy(cfg), "reader": "tree", "target": "packet", "target_scale": .003,
        "step_semantics": "matched_candidate_batch_attempts",
        "identity": {"reader": "TREE", "target": "packet", "student_sha256": student_sha,
                     "teacher_sha256": teacher_sha, "feature_spec": spec, "protocol": deepcopy(protocol)},
        "feature_schema": spec, "protocol": deepcopy(protocol), "utility_protocol": deepcopy(protocol),
        "provenance": {"compact": student_sha, "teacher": teacher_sha, "fit_objective": "regression"},
        "model": build_scorer(8, key_width=4).state_dict(),
    }
    torch.save(router, router_path)
    pool = [{"task": task, "episode_id": f"episode_{episode}"}
            for task in cfg["data"]["tasks"] for episode in (3, 5)]
    parent_path = tmp_path / "parent.json"
    parent = {"training_pool": pool, "diagnostic_episodes": [], "reserved_validation_episodes": [],
              "episode_partitions": [{**row, "partition": "train"} for row in pool],
              "configuration": deepcopy(cfg)}
    parent_path.write_text(json.dumps(parent))
    study = {"parent_manifest": str(parent_path), "parent_manifest_sha256": file_sha256(parent_path),
             "training_pool": deepcopy(pool), "student": {"sha256": student_sha},
             "protocol": {"fit_states": 4096}, "dependencies": {"teacher_sha256": teacher_sha}}
    study_path = tmp_path / "study4k.json"
    study_path.write_text(json.dumps(study))
    calls = []

    def verified_study(path, **kwargs):
        calls.append((Path(path), kwargs))
        return deepcopy(study)

    monkeypatch.setattr(utility_router_study, "verify_study", verified_study)
    return SimpleNamespace(cfg=cfg, student=student_path, router=router_path, study_path=study_path,
                           study=study, parent=parent, parent_path=parent_path, alignment=alignment,
                           calls=calls, output=tmp_path / "ppo",
                           source={"git": "1" * 40, "source_sha256": "b" * 64, "dirty": False})


def prepare(inputs, **options):
    return module.prepare_manifest(inputs.student, inputs.router, inputs.study_path, inputs.cfg,
                                   inputs.output, options=options, source=inputs.source)


def update_checkpoint(path, change):
    state = load_checkpoint(path)
    change(state)
    torch.save(state, path)


def test_real_preflight_adopts_matching_16k_router_with_4k_pool_without_cache_scan(inputs, monkeypatch):
    manifest = prepare(inputs)
    assert inputs.calls == [(inputs.study_path, {"verify_source": False, "verify_dependencies": False})]
    assert manifest["utility_protocol"]["fit_states"] == 16384
    assert manifest["student_step"] == 95000 and manifest["initial_router_step"] == 20000
    assert manifest["configuration"]["evaluation"]["split"] == "train"
    assert manifest["configuration"]["model"]["execute"] == 8
    assert inputs.cfg["model"]["execute"] == 4  # Caller and frozen student are not mutated.
    assert load_checkpoint(inputs.output / "frozen/student.pt")["config"]["model"]["execute"] == 4
    assert manifest["options"]["updates"] == 16 and manifest["options"]["actor_workers"] == 8
    assert manifest["options"]["episodes_per_update"] == 32
    assert manifest["options"]["gamma"] == 1 and manifest["options"]["lr"] == 3e-5
    assert manifest["dependencies"]["student"]["sha256"] == file_sha256(inputs.student)
    assert manifest["dependencies"]["initial_router"]["sha256"] == file_sha256(inputs.router)
    assert {row["episode_idx"] for row in manifest["training_pool"]} == {3, 5}
    assert json.loads((inputs.output / "frozen/policy_config.json").read_text()) == manifest["configuration"]
    monkeypatch.setattr(module, "source_revision", lambda: deepcopy(inputs.source))
    assert module.verify_manifest(inputs.output / "manifest.json") == manifest
    assert prepare(inputs) == manifest  # Idempotent preparation preserves immutable snapshots.


@pytest.mark.parametrize("field,value", [
    ("verified", False), ("verified", "true"), ("dataset_revision", "old"),
    ("benchmark_revision", "old"), ("simulator_revision", "old"), ("convention", "unresolved"),
    ("convention", "synthetic_post_action_v1"), ("synthetic", True),
])
def test_alignment_must_be_verified_and_revision_level(inputs, field, value):
    record = json.loads(inputs.alignment.read_text())
    record[field] = value
    inputs.alignment.write_text(json.dumps(record))
    with pytest.raises((ValueError, RuntimeError)):
        prepare(inputs)
    assert not (inputs.output / "manifest.json").exists()


@pytest.mark.parametrize("section,key,value", [
    ("model", "action_stride", 1), ("data", "observation_stride", 1),
    ("model", "horizon", 32), ("model", "flow_steps", 4),
    ("model", "proprioception_mode", "all"), ("model", "condition_on_previous_commands", True),
])
def test_only_declared_execute_override_can_change_the_frozen_contract(inputs, section, key, value):
    inputs.cfg[section][key] = value
    with pytest.raises(ValueError, match="contract mismatch"):
        prepare(inputs)


@pytest.mark.parametrize("kind", ["student", "teacher", "reader"])
def test_router_must_reference_exact_student_teacher_and_reader(inputs, kind):
    def alter(state):
        if kind == "reader":
            state["reader"] = "flat"
            state["identity"]["reader"] = "FLAT"
        else:
            state["identity"][f"{kind}_sha256"] = "f" * 64
            state["provenance"]["compact" if kind == "student" else "teacher"] = "f" * 64
    update_checkpoint(inputs.router, alter)
    with pytest.raises(ValueError, match="differs"):
        prepare(inputs)


def test_foreign_student_rejected_before_router_adoption(inputs):
    update_checkpoint(inputs.student, lambda state: state.update(step=96000))
    with pytest.raises(ValueError, match="student differs"):
        prepare(inputs)


def test_reserved_or_nontraining_scenes_cannot_enter_ppo(inputs):
    inputs.parent["reserved_validation_episodes"] = [inputs.parent["training_pool"][0]]
    inputs.parent_path.write_text(json.dumps(inputs.parent))
    inputs.study["parent_manifest_sha256"] = file_sha256(inputs.parent_path)
    with pytest.raises(ValueError, match="excluded episodes"):
        prepare(inputs)


def enable_miniature_clip(inputs, monkeypatch):
    from stmem.vision import frozen
    backbone = inputs.output.parent / "synthetic_clip.pt"
    backbone.write_bytes(b"synthetic miniature CLIP artifact; never executed")
    expected = file_sha256(backbone)
    # Substitute only the externally published artifact digest. The real path,
    # hash, visual-identity and mismatch validation below still run unchanged.
    monkeypatch.setitem(frozen._DEFAULTS, "checkpoint_sha256", expected)
    spec = {"mode": "clip_rn50_layer1", "checkpoint": str(backbone), "checkpoint_sha256": expected}
    inputs.cfg["model"]["visual_features"] = deepcopy(spec)
    update_checkpoint(inputs.student, lambda state: state["config"]["model"].update(visual_features=deepcopy(spec)))
    student_sha = file_sha256(inputs.student)
    inputs.study["student"]["sha256"] = student_sha
    def router_change(state):
        state["config"]["model"]["visual_features"] = deepcopy(spec)
        state["identity"]["student_sha256"] = student_sha
        state["provenance"]["compact"] = student_sha
    update_checkpoint(inputs.router, router_change)
    return backbone


def test_frozen_visual_backbone_is_hashed_before_preparing_and_on_resume(inputs, monkeypatch):
    backbone = enable_miniature_clip(inputs, monkeypatch)
    manifest = prepare(inputs)
    assert manifest["dependencies"]["visual_backbone"] == {
        "path": str(backbone.resolve()), "sha256": file_sha256(backbone)}
    assert module.verify_manifest(inputs.output / "manifest.json", verify_source=False) == manifest
    backbone.write_bytes(b"corrupt artifact")
    with pytest.raises(ValueError, match="dependency changed"):
        module.verify_manifest(inputs.output / "manifest.json", verify_source=False)


def test_corrupt_frozen_visual_backbone_cannot_be_snapshotted(inputs, monkeypatch):
    backbone = enable_miniature_clip(inputs, monkeypatch)
    backbone.write_bytes(b"corrupt artifact")
    with pytest.raises(ValueError, match="backbone is missing or changed"):
        prepare(inputs)
    assert not (inputs.output / "manifest.json").exists()


@pytest.mark.parametrize("name", ["student", "initial_router", "alignment", "study"])
def test_verification_rejects_changed_frozen_dependencies(inputs, name):
    manifest = prepare(inputs)
    Path(manifest["dependencies"][name]["path"]).write_bytes(b"changed dependency")
    with pytest.raises(ValueError, match="dependency changed"):
        module.verify_manifest(inputs.output / "manifest.json", verify_source=False)


def test_verification_rejects_manifest_source_or_setting_changes(inputs, monkeypatch):
    manifest = prepare(inputs)
    path = inputs.output / "manifest.json"
    monkeypatch.setattr(module, "source_revision", lambda: {"source_sha256": "different"})
    with pytest.raises(ValueError, match="source changed"):
        module.verify_manifest(path)
    manifest["options"]["updates"] += 1
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="identity changed"):
        module.verify_manifest(path, verify_source=False)


def test_preparation_does_not_change_an_existing_fixed_budget(inputs):
    prepare(inputs)
    with pytest.raises(ValueError, match="immutable"):
        prepare(inputs, updates=32)
