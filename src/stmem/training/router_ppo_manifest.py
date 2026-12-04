"""Sealed, training-only inputs for the bounded on-policy router experiment."""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import random
import re

from stmem.config import load_config, source_revision, validate_config
from stmem.data.paths import alignment_path
from stmem.inspection.refinement_data import seal_manifest, stable_seed
from stmem.training.checkpoints import atomic_copy, atomic_json, file_sha256
from stmem.training.runtime import load_checkpoint, validate_policy_config

SCHEMA = "router_ppo_experiment_v1"


def training_pool(study):
    """Use exactly the existing fitting pool, not diagnostic/official val scenes."""
    from stmem.training.utility_router_study import validate_pool
    parent = json.loads(Path(study["parent_manifest"]).read_text())
    if file_sha256(study["parent_manifest"]) != study["parent_manifest_sha256"]:
        raise ValueError("Router parent manifest changed")
    if study["training_pool"] != parent["training_pool"]:
        raise ValueError("PPO training pool differs from the original study")
    keys = validate_pool(parent)
    rows = []
    for task, episode in sorted(keys):
        match = re.fullmatch(r"episode_([0-9]+)", episode)
        if match is None or not 0 <= int(match[1]) < 100:
            raise ValueError("PPO requires released official training episode IDs 0..99")
        rows.append({"task": task, "episode_idx": int(match[1]), "episode_id": episode})
    return rows


def validate_alignment(cfg):
    from stmem.data.alignment import BENCHMARK_REVISION, SIMULATOR_REVISION
    from stmem.data.download import REVISION
    from stmem.data.canonical import action_alignment_offset
    path = alignment_path(cfg).resolve()
    record = json.loads(path.read_text())
    if (record.get("verified") is not True or record.get("dataset_revision") != REVISION
            or record.get("benchmark_revision") != BENCHMARK_REVISION
            or record.get("simulator_revision") != SIMULATOR_REVISION
            or record.get("synthetic")
            or record.get("convention") not in ("post_action_v1", "pre_action_v1")):
        raise ValueError("PPO requires a verified revision-level real-data alignment record")
    action_alignment_offset(record.get("convention", "unresolved"))
    return {"path": str(path), "sha256": file_sha256(path), "convention": record["convention"],
            "dataset_revision": REVISION, "benchmark_revision": BENCHMARK_REVISION,
            "simulator_revision": SIMULATOR_REVISION}


def options_with_defaults(options):
    from stmem.training.router_ppo_core import DEFAULT_OPTIONS, resolve_options
    defaults = {**DEFAULT_OPTIONS, "updates": 16, "episodes_per_update": 32,
              "seed": 20261204, "reader": "TREE", "num_gpus": 4,
              "workers_per_gpu": 2, "threads_per_worker": 2, "retain_rollouts": False}
    if set(options) - defaults.keys() - {"actor_workers"}:
        raise ValueError("Unknown PPO experiment options")
    result = {**defaults, **options}
    resolve_options({key: result[key] for key in DEFAULT_OPTIONS})
    if result["critic_hidden"] != 128 or not isinstance(result["retain_rollouts"], bool):
        raise ValueError("The preliminary PPO critic is width 128; retain_rollouts must be boolean")
    for key in ("updates", "episodes_per_update", "num_gpus", "workers_per_gpu", "threads_per_worker"):
        if isinstance(result[key], bool) or not isinstance(result[key], int) or result[key] < 1:
            raise ValueError(f"PPO {key} must be a positive integer")
    workers = result["num_gpus"] * result["workers_per_gpu"]
    if options.get("actor_workers", workers) != workers:
        raise ValueError("PPO actor count differs from the GPU/worker allocation")
    result["actor_workers"] = workers
    if isinstance(result["seed"], bool) or not isinstance(result["seed"], int) or not 0 <= result["seed"] < 2**32:
        raise ValueError("PPO seed must be an unsigned 32-bit integer")
    if result["reader"] not in ("TREE", "FLAT") or result["gamma"] != 1.0:
        raise ValueError("PPO uses TREE/FLAT and undiscounted terminal success returns")
    if result["actor_workers"] > result["episodes_per_update"]:
        raise ValueError("More rollout workers than planned episodes in a round")
    return result


def prepare_manifest(checkpoint, router_checkpoint, study_manifest, config, output, *, options, source):
    """CPU-only preflight; no label inventory, encoded cache scan or simulator."""
    from stmem.training.utility_router_study import verify_study
    from stmem.training.utility_routers import load_utility_router
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    options = options_with_defaults(options)
    study = verify_study(study_manifest, verify_source=False, verify_dependencies=False)
    checkpoint, router_checkpoint, study_manifest = map(lambda p: Path(p).resolve(),
                                                       (checkpoint, router_checkpoint, study_manifest))
    student_sha, router_sha = file_sha256(checkpoint), file_sha256(router_checkpoint)
    if student_sha != study["student"]["sha256"]:
        raise ValueError("PPO student differs from the router study's frozen student")
    state = load_checkpoint(checkpoint)
    if state.get("stage") != "compact" or state["config"].get("debug"):
        raise ValueError("PPO requires the real shared compact policy")
    _, initial = load_utility_router(router_checkpoint, expected_student_sha256=student_sha,
                                    expected_teacher_sha256=study["dependencies"]["teacher_sha256"],
                                    expected_reader=options["reader"])
    protocol = initial["utility_protocol"]
    cfg = deepcopy(config) if isinstance(config, dict) else load_config(config)
    # The accepted utility rollout executes eight targets rather than the
    # checkpoint's original execute setting. Authorize ONLY that declared field.
    cfg["model"]["execute"] = protocol["execute_targets"]
    compatible = deepcopy(cfg)
    compatible["model"]["execute"] = state["config"]["model"]["execute"]
    validate_policy_config(state["config"], compatible)
    if (cfg.get("debug") or cfg["data"].get("synthetic")
            or cfg["model"]["flow_steps"] != protocol["flow_steps"]):
        raise ValueError("PPO must preserve real observations and frozen flow integration")
    tasks = cfg["data"]["tasks"]
    pool = training_pool(study)
    if set(tasks) != {row["task"] for row in pool} or len(tasks) != len(set(tasks)):
        raise ValueError("PPO tasks must exactly match the designated fitting pool")
    if options["episodes_per_update"] % len(tasks):
        raise ValueError("episodes_per_update must be a multiple of task count for exact task balance")
    alignment = validate_alignment(cfg)
    cfg["evaluation"]["split"] = "train"
    cfg["evaluation"].pop("utility_routing", None)
    cfg["tracking"].update(enabled=True, project="chronotree-routers", group="router-ppo")
    validate_config(cfg)
    frozen = output / "frozen"
    frozen.mkdir(exist_ok=True)
    for src, dest in ((checkpoint, frozen / "student.pt"), (router_checkpoint, frozen / "initial_router.pt")):
        atomic_copy(src, dest, immutable=True)
    # Check that mutable input names did not change during snapshot creation.
    if (file_sha256(frozen / "student.pt") != student_sha
            or file_sha256(frozen / "initial_router.pt") != router_sha):
        raise ValueError("An input checkpoint changed during PPO preparation")
    dependencies = {
        "student": {"path": str(frozen / "student.pt"), "sha256": student_sha},
        "initial_router": {"path": str(frozen / "initial_router.pt"), "sha256": router_sha},
        "study": {"path": str(study_manifest), "sha256": file_sha256(study_manifest)},
        "alignment": alignment,
    }
    from stmem.vision.frozen import resolve_visual_features
    visual = resolve_visual_features(cfg)
    if visual["mode"] != "xyzrgb":
        path = Path(visual["checkpoint"])
        if not path.is_file() or file_sha256(path) != visual["checkpoint_sha256"]:
            raise ValueError("Pinned frozen visual backbone is missing or changed")
        dependencies["visual_backbone"] = {"path": str(path.resolve()), "sha256": visual["checkpoint_sha256"]}
    manifest = seal_manifest({"schema": SCHEMA, "source": source, "configuration": cfg,
                              "options": options, "dependencies": dependencies,
                              "utility_protocol": protocol, "training_pool": pool,
                              "student_step": state["step"], "initial_router_step": initial["step"],
                              "teacher_sha256": study["dependencies"]["teacher_sha256"],
                              "reward": {"success": 1., "fail": 0., "timeout": 0.,
                                         "discount": 1., "scope": "terminal_official_training_task_status",
                                         "infrastructure": "abort_round_reuse_same_scene_and_actor"},
                              "scope": "preliminary_router_only_on_policy_task_success",
                              "checkpoint_selection": "fixed_final_endpoint; no validation feedback in updates"})
    path = output / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("PPO plan is immutable; choose a new name for changed settings")
    atomic_json(manifest, path)
    atomic_json(cfg, frozen / "policy_config.json")
    return manifest


def verify_manifest(path, *, verify_source=True):
    manifest = json.loads(Path(path).read_text())
    if manifest.get("schema") != SCHEMA or seal_manifest(manifest)["experiment_id"] != manifest.get("experiment_id"):
        raise ValueError("PPO manifest identity changed")
    if verify_source and manifest["source"]["source_sha256"] != source_revision()["source_sha256"]:
        raise ValueError("PPO source changed; use its exported runtime")
    for dependency in manifest["dependencies"].values():
        if file_sha256(dependency["path"]) != dependency["sha256"]:
            raise ValueError(f"PPO dependency changed: {dependency['path']}")
    if options_with_defaults(manifest["options"]) != manifest["options"]:
        raise ValueError("PPO options are not canonical")
    return manifest


def episode_roster(manifest, update):
    """Task balanced, no replacement within a shuffled per-task pool cycle.

    Update/slot-addressed seeds and episodes are independent of worker assignment
    and completion order. They are bookkeeping, never router inputs.
    """
    if not 1 <= update <= manifest["options"]["updates"]:
        raise ValueError("PPO round outside the declared experiment")
    tasks, options = manifest["configuration"]["data"]["tasks"], manifest["options"]
    pool = defaultdict(list)
    for row in manifest["training_pool"]:
        pool[row["task"]].append(row)
    result = []
    for slot in range(options["episodes_per_update"]):
        task = tasks[slot % len(tasks)]
        ordinal = ((update - 1) * options["episodes_per_update"] + slot) // len(tasks)
        cycle, offset = divmod(ordinal, len(pool[task]))
        order = sorted(pool[task], key=lambda x: x["episode_idx"])
        random.Random(stable_seed(options["seed"], task, cycle, "ppo_pool")).shuffle(order)
        result.append({**order[offset], "slot": slot, "update": update, "split": "train",
                       "seed": stable_seed(options["seed"], task, ordinal, "ppo_rollout") % (2**63 - 1)})
    return result
