"""Staged training with deterministic sampling and coherent checkpointed resume."""

from __future__ import annotations
import argparse
from contextlib import ExitStack, nullcontext
import json
import math
import os
from pathlib import Path
import random
import time
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from stmem.config import (
    dependency, digest, load_config, run_dir, source_revision, uses_live_student_tokenizer, validate_config,
)
from stmem.models.policy import MemoryPolicy, choose_records
from stmem.models.action_flow import flow_sample, masked_mse
from stmem.training.data import TrainingData, rank_positions
from stmem.training.loader import PolicyBatchLoader, positive_prefetch_factor, runtime_loader_settings
from stmem.training.forks import COMMAND_FLAG, load_fork_checkpoint, schedule_steps, validate_teacher_fork
from stmem.training.continuation import continuation_record as teacher_continuation_record
from stmem.training.logging_options import (
    nonnegative_attention_every,
    positive_log_every,
    positive_progress_seconds,
    resolve_logging,
)
from stmem.training.progress import TrainingProgress, print_json
from stmem.training.runtime import (
    distributed_setup,
    seed_all,
    load_checkpoint,
    validate_selection,
    validate_policy_config,
    environment_manifest,
)
from stmem.training.checkpoints import (
    atomic_checkpoint_link,
    atomic_save,
    atomic_json,
    capture_rng,
    restore_rng,
    mark_complete,
    file_sha256,
    positive_checkpoint_every,
    resolve_checkpointing,
)
from stmem.tracking import RunTracker
from stmem.evaluation.timing import process_memory


def context_sample(policy, evidence, cfg, position):
    rng = random.Random(cfg["seed"] * 1000003 + position)
    mixture = cfg["training"]["context_mix"]
    # Exact proportions per 20 global positions, with a permuted deterministic cycle.
    families = [name.upper() for name, fraction in mixture.items() for _ in range(round(fraction * 20))]
    random.Random(cfg["seed"] + position // 20).shuffle(families)
    method = families[position % len(families)]
    budget = cfg["model"]["budgets"][(position // len(families)) % len(cfg["model"]["budgets"])]
    roots = len(evidence.archive.roots)
    if roots > budget:
        raise ValueError(f"{roots} roots exceed budget {budget}")
    if method != "CURRENT" and rng.random() < cfg["training"]["intermediate_probability"]:
        budget = rng.randint(max(roots, 1), budget)
    return choose_records(evidence, method, budget, rng=rng).records


def bounded_continuation_record(cfg, saved, endpoint):
    """Extend a completed compact run while keeping its original constant LR tail."""
    training = cfg["training"]
    original, decay = training["steps"], schedule_steps(training)
    start = saved["step"]
    if isinstance(endpoint, bool) or not isinstance(endpoint, int) or endpoint <= max(original, start):
        raise ValueError("--continue-to-step must exceed the original budget and saved optimizer step")
    if start < max(original, decay):
        raise ValueError("Bounded compact continuation requires the original training and LR decay to be complete")
    expected = {
        "mode": "bounded_constant_lr_tail_v1",
        "original_steps": original,
        "schedule_steps": decay,
        "final_lr": 0.1 * training["lr"],
    }
    previous = saved.get("continuation")
    if previous is None:
        return {**expected, "enabled_at_step": start, "intended_final_step": endpoint}
    if (not isinstance(previous, dict)
            or set(previous) != {*expected, "enabled_at_step", "intended_final_step"}
            or any(previous[key] != value for key, value in expected.items())):
        raise ValueError("Invalid bounded continuation record or changed original LR schedule")
    enabled_at, previous_end = previous["enabled_at_step"], previous["intended_final_step"]
    if (isinstance(enabled_at, bool) or not isinstance(enabled_at, int)
            or not max(original, decay) <= enabled_at <= start
            or isinstance(previous_end, bool) or not isinstance(previous_end, int)
            or previous_end <= enabled_at or start > previous_end):
        raise ValueError("Invalid bounded continuation step metadata")
    if endpoint < previous_end:
        raise ValueError("Cannot shorten an already declared compact continuation endpoint")
    return {**previous, "intended_final_step": endpoint}


def continuation_record(cfg, saved, *, requested, continue_to_step=None):
    """Keep runtime-only compact extension out of the encoded-cache identity."""
    if continue_to_step is not None:
        if requested:
            raise ValueError("Choose --continue-to-step or --train-until-stopped, not both")
        return bounded_continuation_record(cfg, saved, continue_to_step)
    previous = saved.get("continuation")
    if isinstance(previous, dict) and previous.get("mode") == "bounded_constant_lr_tail_v1":
        raise ValueError("This checkpoint uses bounded continuation; resume with --continue-to-step")
    return teacher_continuation_record(cfg, saved, requested=requested)


def train_policy(
    cfg,
    stage,
    *,
    resume=None,
    fork_from=None,
    fork_sha256=None,
    stop_file=None,
    log_every=None,
    progress_every_seconds=None,
    attention_every=None,
    rollout_routers=False,
    router_fit_states=None,
    router_fit_labels=None,
    scratch_no_recompute=False,
    checkpoint_every=None,
    prefetch_factor=None,
    train_until_stopped=False,
    continue_to_step=None,
):
    validate_config(cfg)
    if rollout_routers and (stage != "compact" or not cfg["training"].get("periodic_rollouts", {}).get("enabled")):
        raise ValueError("--rollout-routers requires a compact student with periodic rollouts enabled")
    if router_fit_states is not None and (not rollout_routers or type(router_fit_states) is not int or router_fit_states < 1):
        raise ValueError("--router-fit-states requires --rollout-routers and a positive decision count")
    if router_fit_labels is not None:
        if not rollout_routers or type(router_fit_labels) is not int or router_fit_labels < 1:
            raise ValueError("--router-fit-labels requires --rollout-routers and a positive candidate-label count")
        if router_fit_states is not None:
            raise ValueError("Choose either --router-fit-labels or --router-fit-states")
    if scratch_no_recompute and (stage != "compact" or cfg["training"].get("student_initialization") != "scratch"):
        raise ValueError("--scratch-no-recompute applies only to compact training from scratch")
    if "tree_refinement_candidates" in cfg["training"]:
        settings = cfg["training"]
        count = settings["tree_refinement_candidates"]
        if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 8:
            raise ValueError("training.tree_refinement_candidates must be an integer from 1 to 8")
        mixture = {family.lower(): weight for family, weight in settings["context_mix"].items() if weight}
        if count > 1 and (stage != "compact" or mixture != {"tree": 1.0} or cfg["model"]["decoder"] != "flow"
                          or settings.get("student_initialization", "teacher") != "teacher"
                          or not settings.get("hierarchy_cache_root") or settings.get("utility_study")):
            raise ValueError("Best-of-K requires an indexed compact flow student with an exclusive random TREE sampler")
    if resume and fork_from:
        raise ValueError("Choose either resume or fork_from, not both")
    if train_until_stopped and (stage != "teacher" or not resume):
        raise ValueError("--train-until-stopped requires teacher training with --resume")
    if continue_to_step is not None:
        if stage != "compact" or not resume or train_until_stopped:
            raise ValueError("--continue-to-step requires compact training with --resume")
        if (isinstance(continue_to_step, bool) or not isinstance(continue_to_step, int)
                or continue_to_step <= cfg["training"]["steps"]):
            raise ValueError("--continue-to-step must exceed the original optimizer-step budget")
    if fork_sha256 and not fork_from:
        raise ValueError("fork_sha256 requires fork_from")
    if cfg["model"].get("history_mode", "full") == "none" and stage != "teacher":
        raise ValueError("Current-only ablation training supports the teacher stage only")
    if fork_from and stage != "teacher":
        raise ValueError("Only teacher checkpoints support matched continuations")
    logging = resolve_logging(cfg, log_every, progress_every_seconds, attention_every)
    checkpointing = resolve_checkpointing(cfg, checkpoint_every)
    loader_settings = runtime_loader_settings(cfg, prefetch_factor)
    rank = int(os.environ.get("RANK", "0"))
    directory = run_dir(cfg, stage)
    if fork_from:
        if rank == 0 and directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"Teacher fork needs a new empty run directory: {directory}")
        # All ranks verify the same immutable input before model construction.
        actual_hash = file_sha256(fork_from)
        if fork_sha256 is not None and fork_sha256 != actual_hash:
            raise ValueError("Teacher fork checkpoint SHA256 mismatch")
        fork_sha256 = actual_hash
    if rank == 0 and not resume and (directory / "last.pt").exists():
        raise FileExistsError(f"Existing run: {directory}; use --resume explicitly")
    with RunTracker(
        cfg,
        directory,
        job_type=stage,
        name=cfg.get("tracking", {}).get("name"),
        rank=rank,
        resume=bool(resume),
        metadata={
            "resume_checkpoint": str(resume) if resume else None,
            "fork_checkpoint": str(fork_from) if fork_from else None,
            "fork_sha256": fork_sha256,
            "logging": logging,
            "rollout_routers": rollout_routers or cfg["training"].get("periodic_rollouts", {}).get("router_evaluation", False),
            "scratch_no_recompute": scratch_no_recompute,
            "router_fit_states": router_fit_states,
            "router_fit_labels": router_fit_labels,
            "checkpointing": checkpointing,
            "loader": loader_settings,
            "train_until_stopped": train_until_stopped,
            "continue_to_step": continue_to_step,
        },
    ) as tracker:
        with TrainingProgress(directory, logging["progress_every_seconds"], rank=rank) as progress:
            progress.update("device_setup", stage=stage, run_attempt=tracker.identity.get("attempt"))
            with ExitStack() as resources:
                result = _train_policy(
                    cfg,
                    stage,
                    resume=resume,
                    train_until_stopped=train_until_stopped,
                    continue_to_step=continue_to_step,
                    fork_from=fork_from,
                    fork_sha256=fork_sha256,
                    stop_file=stop_file,
                    tracker=tracker,
                    logging=logging,
                    rollout_routers=rollout_routers,
                    router_fit_states=router_fit_states,
                    router_fit_labels=router_fit_labels,
                    scratch_no_recompute=scratch_no_recompute,
                    checkpointing=checkpointing,
                    loader_settings=loader_settings,
                    progress=progress,
                    resources=resources,
                )
        if result == 75:
            tracker.finish(status="checkpointed_partial", exit_code=75)
        return result


def _train_policy(
    cfg,
    stage,
    *,
    resume=None,
    train_until_stopped=False,
    continue_to_step=None,
    fork_from=None,
    fork_sha256=None,
    stop_file=None,
    tracker,
    logging,
    rollout_routers=False,
    router_fit_states=None,
    router_fit_labels=None,
    scratch_no_recompute=False,
    checkpointing,
    loader_settings,
    progress,
    resources,
):
    from stmem.doctor import choose_precision
    from stmem.data.cache import FrozenCache
    from stmem.data.feature_prefetch import (
        feature_io_metrics,
        reset_feature_io_metrics,
        runtime_feature_io_settings,
    )

    startup_started = time.perf_counter()
    feature_io_settings = runtime_feature_io_settings()
    feature_io_settings["cache_root_override"] = os.environ.get("STMEM_FEATURE_CACHE_ROOT") or None
    device, rank, world = distributed_setup()
    seed_all(cfg["seed"] + rank)
    if device.type == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    batch = cfg["training"]["effective_batch"]
    if batch % world:
        raise ValueError("Effective batch must be divisible by world size")
    local_n = batch // world
    microbatch = min(cfg["training"]["microbatch"], local_n)

    def startup_progress(phase, **values):
        if rank != 0:
            return
        record = {
            "event": "training_startup",
            "stage": stage,
            "phase": phase,
            "elapsed_seconds": time.perf_counter() - startup_started,
            **values,
        }
        print_json(record)
        progress.update("startup/" + phase)
        # Resume's optimizer position is not known yet. Publish summaries, not
        # history rows with an invented optimizer step, during initialization.
        tracker.summary({f"startup/{key}": value for key, value in record.items() if key != "event"})

    def data_progress(event):
        values = dict(event)
        phase = values.pop("phase")
        values["data_elapsed_seconds"] = values.pop("elapsed_seconds")
        startup_progress(phase, **values)

    data_started = time.perf_counter()
    data = TrainingData(cfg, progress=data_progress if rank == 0 else None)
    from stmem.training.utility_study import restrict_training_pool, study_settings

    study = study_settings(cfg)
    study_pool = restrict_training_pool(data, cfg)
    data_seconds = time.perf_counter() - data_started
    startup_progress("model_initializing", data_seconds=data_seconds)
    policy = MemoryPolicy(cfg)
    if scratch_no_recompute:
        policy.encoder.checkpoint_blocks = False
    feature_io_enabled = bool(policy.encoder.visual.visual_feature_dim)
    feature_io_settings["active"] = feature_io_enabled
    for option in ("pinned_host_buffers", "asynchronous_transfer"):
        feature_io_settings[option] = bool(
            feature_io_settings[option] and feature_io_enabled and device.type == "cuda"
        )
    dependencies = {}
    cache = None
    initialization = cfg["training"].get("student_initialization")
    live_student = uses_live_student_tokenizer(cfg)
    cached_compact = stage == "compact" and not live_student
    packed_hierarchy = cached_compact and bool(cfg["training"].get("hierarchy_cache_root"))
    normalizer_seconds = None
    if stage != "teacher" and initialization != "scratch":
        startup_progress("dependencies_loading")
        teacher = dependency(cfg, "teacher")
        validate_selection(teacher, debug=cfg.get("debug", False) and data.synthetic)
        initial = load_checkpoint(teacher)
        if initialization == "teacher_trainable_tokenizer" and initial.get("stage") != "teacher":
            raise ValueError("Trainable-tokenizer transfer requires a selected teacher checkpoint")
        validate_policy_config(initial["config"], cfg)
        policy.load_state_dict(initial["model"])
        dependencies["teacher"] = file_sha256(teacher)
        if live_student:
            policy.freeze_text_encoder()
        else:
            policy.freeze_encoders()
            cache = FrozenCache(cfg, teacher, data)
            dependencies["cache"] = digest(cache.manifest)
            feature_io_enabled = False
            feature_io_settings.update(active=False, pinned_host_buffers=False, asynchronous_transfer=False)
        if packed_hierarchy:
            from stmem.data.hierarchy_cache import validate_hierarchy_cache

            startup_progress("hierarchy_validating")
            hierarchy_manifest = validate_hierarchy_cache(
                cache.root, cfg["training"]["hierarchy_cache_root"]
            )
            dependencies["hierarchy"] = digest(hierarchy_manifest)
        if study:
            if dependencies["teacher"] != study["teacher_sha256"]:
                raise ValueError("Student study teacher identity changed")
            if Path(cache.root).name != study["encoded_cache_id"]:
                raise ValueError("Student study encoded cache identity changed")
            if Path(cfg["training"]["hierarchy_cache_root"]).name != study["hierarchy_cache_id"]:
                raise ValueError("Student study hierarchy identity changed")
            initialization = study.get("initialization_checkpoint")
            if initialization:
                if file_sha256(initialization) != study["initialization_sha256"]:
                    raise ValueError("Student study initialization checkpoint changed")
                parent = load_checkpoint(initialization)
                if parent["stage"] != "compact":
                    raise ValueError("Study continuation must initialize from a compact checkpoint")
                validate_policy_config(parent["config"], cfg)
                if parent["provenance"]["dependencies"]["teacher"] != dependencies["teacher"]:
                    raise ValueError("Study initialization uses a different accepted teacher")
                for key, value in initial["model"].items():
                    if key.startswith(("encoder.", "text_encoder.", "normalizer.")):
                        if key not in parent["model"] or not torch.equal(value, parent["model"][key]):
                            raise ValueError(f"Study initialization changed frozen tensor {key}")
                policy.load_state_dict(parent["model"])
                del parent
                policy.freeze_encoders()
                dependencies["study_initialization"] = study["initialization_sha256"]
        del initial  # The accepted teacher's optimizer tensors are never used by the student.
    else:
        startup_progress("normalizer_started")
        normalizer_started = time.perf_counter()
        data.fit_normalizer(policy.normalizer)
        normalizer_seconds = time.perf_counter() - normalizer_started
        startup_progress("normalizer_ready", normalizer_seconds=normalizer_seconds)
    if stage == "perceiver":
        policy.add_perceiver()
    policy.to(device).train()
    precision = cfg["training"]["precision"]
    if precision == "auto":
        precision = choose_precision(device)
    if device.type == "cpu":
        precision = "fp32"
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    optimizer = torch.optim.AdamW(
        [p for p in policy.parameters() if p.requires_grad],
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    steps = None if train_until_stopped else cfg["training"]["steps"]
    if continue_to_step is not None:
        steps = continue_to_step
    decay_steps = schedule_steps(cfg["training"])
    warmup = cfg["training"]["warmup_steps"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: 1.0 if study and study.get("initialization_checkpoint") else min((s + 1) / max(warmup, 1), 1.0)
        * (
            0.1
            + 0.9 * (1 + math.cos(math.pi * min(max(s - warmup, 0) / max(decay_steps - warmup, 1), 1))) / 2
        ),
    )
    start = 0
    provenance = {
        "data": data.identity,
        "dependencies": dependencies,
        "model": digest(cfg["model"]),
        "seed": cfg["seed"],
        "world_size": world,
        "effective_batch": batch,
        "training": digest(cfg["training"]),
        "training_engine": "cached_context_batch_v1" if cached_compact else "padded_policy_batch_v1",
        "sampler": data.sampler_version,
        "rank_assignment": "rotating_rank_v1",
    }
    track_best_loss = cfg["training"].get("save_best_loss", False)
    best_loss = None
    fork = None
    continuation = None
    if resume or fork_from:
        startup_progress("fork_loading" if fork_from else "resume_loading")
        saved = load_fork_checkpoint(fork_from, fork_sha256) if fork_from else load_checkpoint(resume)
        if fork_from:
            validate_teacher_fork(saved, cfg, provenance)
            fork = {
                "source_checkpoint": str(Path(fork_from).resolve()),
                "source_sha256": fork_sha256,
                "source_step": saved["step"],
                "source_tracking_id": saved.get("tracking", {}).get("id"),
                "changes": {
                    COMMAND_FLAG: {
                        "before": saved["config"]["model"].get(COMMAND_FLAG, True),
                        "after": cfg["model"].get(COMMAND_FLAG, True),
                    }
                },
                "schedule_steps": decay_steps,
                "intended_final_step": steps,
            }
        else:
            if saved["stage"] != stage or saved["provenance"] != provenance:
                raise ValueError("Resume stage/data/config/dependencies/world size mismatch")
            fork = saved.get("fork")
            continuation = continuation_record(
                cfg, saved, requested=train_until_stopped, continue_to_step=continue_to_step,
            )
        policy.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        start = saved["step"]
        best_loss = saved.get("best_training_loss")
        restore_rng(saved["rng_by_rank"][rank])
        del saved
        if steps is not None and start > steps:
            raise ValueError("Resume checkpoint is beyond the intended optimizer-step budget")
    directory = run_dir(cfg, stage)
    revision = source_revision()
    environment = environment_manifest()
    if rank == 0:
        directory.mkdir(parents=True, exist_ok=True)
        if not resume and (directory / "last.pt").exists():
            raise FileExistsError(f"Existing run: {directory}; use --resume explicitly")
        if steps is None or start < steps:
            (directory / "complete.json").unlink(missing_ok=True)
        atomic_json(cfg, directory / "config.json")
        atomic_json(
            {
                "source": revision,
                "provenance": provenance,
                "precision": precision,
                "device": str(device),
                "environment": environment,
                "synthetic": data.synthetic,
                "logging": logging,
                "checkpointing": checkpointing,
                "loader": loader_settings,
                "fork": fork,
                "continuation": continuation,
                "feature_io": feature_io_settings,
                "student_study": study,
                "student_training_pool": study_pool,
            },
            directory / "manifest.json",
        )
    rollout_settings = cfg["training"].get("periodic_rollouts", {})
    rollouts_enabled = rollout_settings.get("enabled", False)
    rollouts = None
    if rank == 0 and rollouts_enabled:
        from stmem.training.periodic_rollouts import PeriodicRollouts

        family = next(iter(cfg["training"]["context_mix"]))
        rollout_cfg = cfg
        if rollout_routers or rollout_settings.get("router_evaluation"):
            panel = {**rollout_settings, "router_evaluation": True}
            if router_fit_states is not None:
                panel.pop("router_fit_labels", None)
                panel["router_fit_states"] = router_fit_states
            elif router_fit_labels is not None:
                panel.pop("router_fit_states", None)
                panel["router_fit_labels"] = router_fit_labels
            elif "router_fit_states" not in panel and "router_fit_labels" not in panel:
                from stmem.training.periodic_router_fit import DEFAULT_FIT_LABELS
                panel["router_fit_labels"] = DEFAULT_FIT_LABELS
            rollout_cfg = {**cfg, "training": {**cfg["training"], "periodic_rollouts": panel}}
        rollouts = PeriodicRollouts(rollout_cfg, directory, tracker, family=family)
        resources.callback(rollouts.close)
        if resume and start and start % rollouts.every_steps == 0:
            rollouts.maybe_start(start, resume)
    if rank == 0 and resume and best_loss and best_loss["step"] == start:
        # A stop may fall between replacing last.pt and promoting this update.
        atomic_checkpoint_link(resume, directory / "best_loss.pt")
    # Empty historical banks/all-invalid points legitimately leave modality
    # encoders unused. Availability also changes between decisions and ranks.
    forward_policy = policy
    if cached_compact:
        from stmem.training.cached_policy import CachedPolicyForward

        forward_policy = CachedPolicyForward(policy)
    model = (
        DDP(forward_policy, device_ids=[device.index] if device.type == "cuda" else None, find_unused_parameters=True)
        if world > 1
        else forward_policy
    )
    if world > 1:
        torch.distributed.barrier()
    tracker.summary(
        {
            "training/start_step": start,
            "training/completed_steps": start,
            "training/intended_steps": steps,
            "training/train_until_stopped": train_until_stopped,
            "training/continue_to_step": continue_to_step,
            "training/original_intended_steps": cfg["training"]["steps"],
            "training/schedule_steps": decay_steps,
            "training/continuation": continuation,
            "fork": fork,
            "training/world_size": world,
            "training/precision": precision,
            "training/microbatch_size_rank": microbatch,
            "training/microbatches_per_update_rank": math.ceil(local_n / microbatch),
            "training/encoder_block_batch_size": cfg["training"]["encoder_block_batch_size"],
            "model/parameters": sum(p.numel() for p in policy.parameters()),
            "model/trainable_parameters": sum(p.numel() for p in policy.parameters() if p.requires_grad),
            "provenance": provenance,
            "environment": environment,
            "logging": logging,
            "training/checkpointing": checkpointing,
            "training/feature_io": feature_io_settings,
            "training/input_pipeline": (
                "packed_hierarchy_workers_v1" if packed_hierarchy
                else "cached_context_workers_v1" if cached_compact else "packed_observations_v1"
            ),
        }
    )
    records_seen = torch.zeros((), device=device, dtype=torch.long)
    allocated = int(os.environ.get("STMEM_ALLOCATED_GPUS", os.environ.get("STMEM_GPUS", world)))
    from stmem.visualization.diagnostics import PolicyScenes

    scenes = PolicyScenes(cfg, data, policy, tracker, stage=stage, cache=cache, precision=precision)
    from stmem.training.attention import PolicyAttention

    attention = PolicyAttention(
        cfg,
        policy,
        tracker,
        scenes,
        stage=stage,
        every=logging["attention_every"],
        cache=cache,
        precision=precision,
    )
    startup_progress(
        "loader_starting",
        workers_per_rank=cfg["training"].get("workers", 0),
        prefetch_factor=loader_settings["prefetch_factor"],
    )
    loader_started = time.perf_counter()
    loader_class = PolicyBatchLoader
    loader_options = {}
    if cached_compact:
        from stmem.training.cached_loader import CachedPolicyBatchLoader

        loader_class = CachedPolicyBatchLoader
        loader_options = {"cache": cache, "stage": stage, "pin_memory": device.type == "cuda"}
    loader = resources.enter_context(
        loader_class(
            data,
            start=start,
            steps=steps,
            batch=batch,
            rank=rank,
            world=world,
            microbatch=microbatch,
            retain_for_retry=precision == "fp16",
            prefetch_factor=loader_settings["prefetch_factor"],
            **loader_options,
        )
    )
    startup_metrics = {
        "data_seconds": data_seconds,
        "loader_start_seconds": time.perf_counter() - loader_started,
        "total_seconds": time.perf_counter() - startup_started,
    }
    tracker.summary(
        {
            "training/loader_workers_per_rank": loader.workers,
            "training/loader_prefetch_factor": loader.prefetch_factor,
            "training/loader_prefetch_capacity_rank": loader.prefetch_capacity,
            "training/activation_checkpointing": policy.encoder.checkpoint_blocks,
        }
    )
    if normalizer_seconds is not None:
        startup_metrics["normalizer_seconds"] = normalizer_seconds
    startup_progress("training_ready", optimizer_step=start, **startup_metrics)
    progress.update("training_ready", optimizer_steps_completed=start)
    if rank == 0:
        # The checkpoint has now been validated and the optimizer position is
        # known. This row describes startup, not a completed optimizer update.
        tracker.log({f"startup/{key}": value for key, value in startup_metrics.items()}, step=start)
    started = time.perf_counter()

    def save(step, candidate=False):
        own_rng = capture_rng()
        states = [None] * world
        if world > 1:
            torch.distributed.all_gather_object(states, own_rng)
        else:
            states[0] = own_rng
        if rank == 0:
            payload = {
                "model": policy.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "rng_by_rank": states,
                "step": step,
                "sampler": {
                    "next_global_position": step * batch,
                    "boundary": "optimizer_step",
                    "version": data.sampler_version,
                    "rank_assignment": "rotating_rank_v1",
                },
                "stage": stage,
                "config": cfg,
                "provenance": provenance,
                "source": revision,
                "environment": environment,
                "tracking": dict(tracker.identity),
                "logging": logging,
                "checkpointing": checkpointing,
                "loader": loader_settings,
                "fork": fork,
                "continuation": continuation,
            }
            if track_best_loss:
                payload["best_training_loss"] = best_loss
            atomic_save(payload, directory / "last.pt")
            tracker.checkpoint(directory / "last.pt", step)
            if candidate:
                path = directory / f"step_{step:08d}.pt"
                if path.exists():
                    raise FileExistsError(f"Immutable candidate already exists: {path}")
                atomic_checkpoint_link(directory / "last.pt", path)

    step = start
    consecutive_overflows = 0
    total_overflows = 0
    while steps is None or step < steps:
        update_started = time.perf_counter()
        reset_feature_io_metrics()
        optimizer.zero_grad(set_to_none=True)
        local_loss = torch.zeros((), device=device)
        update_leaves = torch.zeros((), device=device, dtype=torch.long)
        context_tokens = torch.zeros((), device=device, dtype=torch.long)
        refinement_totals = (torch.zeros(2, device=device)
                             if cfg["training"].get("tree_refinement_candidates", 1) > 1 else None)
        history_lengths = []
        data_loading_seconds = 0.0
        worker_load_seconds = 0.0
        worker_pack_seconds = 0.0
        cache_worker_seconds = 0.0
        context_worker_seconds = 0.0
        block_cache_hits = block_cache_misses = 0
        hierarchy_read_seconds = hierarchy_select_seconds = hierarchy_residual_seconds = 0.0
        hierarchy_read_bytes = 0
        study_rows = []
        progress.begin_update(step, local_n)
        positions = rank_positions(step, batch, rank, world)
        prepared_batches = loader.read_update(step)
        for local_index in range(0, local_n, microbatch):
            batch_positions = positions[local_index : local_index + microbatch]
            progress.update(
                "loading_batch",
                example_in_update_rank=local_index + 1,
                global_sample_position=batch_positions[0],
                microbatch_size_rank=len(batch_positions),
                task=None,
                episode_id=None,
                decision_index=None,
                conditioning_frames=None,
                execution_history_frames=None,
            )
            loading_started = time.perf_counter()
            loaded = next(prepared_batches)
            data_loading_seconds += time.perf_counter() - loading_started
            worker_load_seconds += loaded.load_seconds
            worker_pack_seconds += loaded.pack_seconds
            if cached_compact:
                decisions = loaded.metadata
                packed = None
                action = loaded.target_chunk.to(device, non_blocking=True)
                valid = loaded.target_valid.to(device, non_blocking=True)
                lengths = list(loaded.history_lengths)
                cache_worker_seconds += loaded.cache_seconds
                context_worker_seconds += loaded.context_seconds
                block_cache_hits += loaded.block_cache_hits
                block_cache_misses += loaded.block_cache_misses
                hierarchy_read_seconds += loaded.hierarchy_read_seconds
                hierarchy_select_seconds += loaded.hierarchy_select_seconds
                hierarchy_residual_seconds += loaded.hierarchy_residual_seconds
                hierarchy_read_bytes += loaded.hierarchy_read_bytes
            else:
                packed = loaded.packed
                decisions = list(packed.metadata) if cache is None else packed.decisions()
                action = packed.target_chunk.to(device)
                valid = packed.target_valid.to(device)
                lengths = [d.conditioning_frames + d.execution_history_frames for d in packed.metadata]
            history_lengths.extend(lengths)
            metadata = decisions if cached_compact else packed.metadata
            progress.update(
                "cached_context_ready" if cached_compact else "cache_loading" if cache is not None else "encoding_history",
                batch_tasks=[d.task for d in decisions],
                history_frames_min_rank=min(lengths),
                history_frames_max_rank=max(lengths),
                task=decisions[0].task if len(decisions) == 1 else None,
                episode_id=decisions[0].episode_id if len(decisions) == 1 else None,
                decision_index=decisions[0].index if len(decisions) == 1 else None,
                conditioning_frames=metadata[0].conditioning_frames if len(decisions) == 1 else None,
                execution_history_frames=metadata[0].execution_history_frames
                if len(decisions) == 1
                else None,
            )
            evidences = None if cache is None or cached_compact else [cache.evidence(d) for d in decisions]
            sync = model.no_sync() if world > 1 and local_index + len(decisions) < local_n else nullcontext()
            # DDP's no_sync must cover both the forward and backward. Teacher
            # encoders run inside model.forward so DDP tracks their gradients.
            with sync:
                with torch.autocast(device.type, dtype=dtype, enabled=precision != "fp32"):
                    flow_options = {}
                    if study:
                        from stmem.training.utility_study import paired_flow_randomness

                        flow_noise, paired_time = paired_flow_randomness(action, batch_positions, cfg["seed"])
                        flow_options = {"noise": flow_noise, "time": paired_time}
                    noisy, flow_time, target, _ = flow_sample(action, valid, policy.normalizer, **flow_options)
                    if cfg["model"].get("decoder") == "regression":
                        target = policy.normalizer.normalize(action).masked_fill(~valid, 0)
                    if cached_compact:
                        prediction, stats = model(loaded, noisy, flow_time, progress=progress)
                    else:
                        prediction, stats = model(
                            decisions,
                            noisy,
                            flow_time,
                            records=None,
                            evidence=evidences,
                            perceiver=stage == "perceiver",
                            return_stats=True,
                            progress=progress,
                            packed_batch=packed,
                            **({"tree_positions": batch_positions} if live_student else {}),
                        )
                    loss = masked_mse(prediction, target, valid)
                    if study:
                        example_losses = masked_mse(prediction.detach(), target, valid, reduction="none")
                        for row, info, value, u, history_length in zip(
                            loaded.study_contexts, decisions, example_losses.float().cpu().tolist(),
                            flow_time.float().cpu().tolist(), lengths,
                        ):
                            study_rows.append({**row, "task": info.task, "episode_id": info.episode_id,
                                               "decision_index": info.index, "loss": value, "flow_time": u,
                                               "history_frames": history_length, "phase": info.phase})
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss at optimizer step {step}")
                progress.update("backward")
                # Equal example weight, including a smaller final microbatch.
                weight = len(decisions) / local_n
                scaler.scale(loss * weight).backward()
            local_loss += loss.detach() * weight
            update_leaves += stats["history_leaves"].sum()
            context_tokens += stats["history_context_tokens"].sum()
            if refinement_totals is not None:
                refinement_totals[0] += stats["refinement_candidates"].sum()
                refinement_totals[1] += stats["refinement_loss_advantage"].sum()
            progress.update("microbatch_complete", examples_completed_rank=local_index + len(decisions))
        records_seen += update_leaves
        progress.update("optimizer_step")
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            policy.parameters(), cfg["training"]["grad_clip"], error_if_nonfinite=precision != "fp16"
        )
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if precision == "fp16" and scaler.get_scale() < old_scale:
            # GradScaler skipped the update. DDP reductions make nonfinite
            # gradients shared across ranks, so every rank retries this position.
            # Neither optimizer-step exposure nor scheduler advances on a skip.
            consecutive_overflows += 1
            total_overflows += 1
            if consecutive_overflows >= 8:
                raise FloatingPointError("Eight consecutive FP16 overflows; retry with FP32 debugging")
            continue
        consecutive_overflows = 0
        scheduler.step()
        current_step = step + 1
        if study and study_rows:
            from stmem.training.utility_study import summarize_training_rows

            # Rank-local rows retain all strata without thousands of W&B panels.
            with (run_dir(cfg, stage) / f"study_strata_rank{rank}.jsonl").open("a") as handle:
                for row in summarize_training_rows(study_rows):
                    handle.write(json.dumps({"step": current_step, **row}, sort_keys=True) + "\n")
        flag = torch.tensor(
            [int(bool(stop_file and Path(stop_file).exists())) if rank == 0 else 0], device=device
        )
        if world > 1:
            torch.distributed.broadcast(flag, 0)
        stopped = bool(flag.item())
        step_seconds = time.perf_counter() - update_started
        progress.finish_update(current_step)
        periodic_checkpoint_due = current_step % checkpointing["periodic_every"] == 0
        retain_checkpoint = (
            current_step in cfg["training"]["checkpoint_steps"]
            or (periodic_checkpoint_due and checkpointing["retain_periodic"])
        )
        checkpoint_due = (
            periodic_checkpoint_due
            or current_step in cfg["training"]["checkpoint_steps"]
            or stopped
            or current_step == steps
        )
        log_due = (
            current_step == start + 1
            or current_step % logging["log_every"] == 0
            or stopped
            or current_step == steps
        )
        if log_due or track_best_loss:
            loss_tensor = local_loss.detach().clone()
            if world > 1:
                torch.distributed.all_reduce(loss_tensor)
                loss_tensor /= world
        improved = False
        if track_best_loss:
            value = float(loss_tensor)
            improved = best_loss is None or value < best_loss["loss"]
            if improved:
                best_loss = {"loss": value, "step": current_step}
        rollout_due = rollouts_enabled and current_step % rollout_settings.get("every_steps", 2000) == 0
        if rollouts:
            rollouts.poll(current_step)
        if checkpoint_due or improved or rollout_due:
            progress.update("checkpoint")
            save(current_step, retain_checkpoint)
            if rank == 0 and improved:
                atomic_checkpoint_link(directory / "last.pt", directory / "best_loss.pt")
                tracker.summary({"checkpoint/best_training_loss": best_loss["loss"],
                                 "checkpoint/best_training_loss_step": current_step})
        if rollouts and rollout_due and not stopped:
            rollouts.maybe_start(current_step, directory / "last.pt")
        if log_due:
            progress.update("logging")
            feature_metrics = {}
            if feature_io_enabled:
                io = feature_io_metrics()
                feature_metrics = {f"feature_{key}_rank": value for key, value in io.items()}
                # Descriptor reads run on producer threads and overlap compute.
                # Report exposed waits and stream-copy durations separately;
                # these components must not be added to obtain step duration.
                # Rank-zero waits alone can hide a slow reader on another GPU.
                maximum_keys = ("read_seconds", "wait_seconds", "transfer_seconds")
                maxima = torch.tensor(
                    [io[key] for key in maximum_keys] + [step_seconds],
                    dtype=torch.float64,
                    device=device,
                )
                if world > 1:
                    torch.distributed.all_reduce(maxima, op=torch.distributed.ReduceOp.MAX)
                values = maxima.tolist()
                feature_metrics.update(
                    {f"feature_{key}_max_rank": value for key, value in zip(maximum_keys, values[:-1])}
                )
                feature_metrics["step_seconds_max_rank"] = values[-1]
            elapsed = time.perf_counter() - started
            cache_metrics = {}
            if cached_compact:
                maxima = torch.tensor([data_loading_seconds, step_seconds], dtype=torch.float64, device=device)
                if world > 1:
                    torch.distributed.all_reduce(maxima, op=torch.distributed.ReduceOp.MAX)
                wait_max, step_max = maxima.tolist()
                cache_metrics = {
                    "cache_worker_seconds_rank": cache_worker_seconds,
                    "context_worker_seconds_rank": context_worker_seconds,
                    "data_wait_seconds_max_rank": wait_max,
                    "step_seconds_max_rank": step_max,
                }
                if refinement_totals is not None:
                    if world > 1:
                        torch.distributed.all_reduce(refinement_totals)
                    candidate_count, advantage = (refinement_totals / batch).tolist()
                    cache_metrics.update(
                        refinement_distinct_candidates_mean=candidate_count,
                        refinement_discovery_mean_minus_selected_mse=advantage,
                    )
                if packed_hierarchy:
                    # Worker component times are overlapping background effort,
                    # not additive wall-time contributions to the update.
                    cache_metrics.update({
                        "hierarchy_read_seconds_rank": hierarchy_read_seconds,
                        "hierarchy_select_seconds_rank": hierarchy_select_seconds,
                        "hierarchy_residual_seconds_rank": hierarchy_residual_seconds,
                        "hierarchy_read_bytes_rank": hierarchy_read_bytes,
                        "hierarchy_index_hits_rank": block_cache_hits,
                        "hierarchy_index_misses_rank": block_cache_misses,
                    })
                else:
                    cache_metrics.update({
                        "cache_block_hits_rank": block_cache_hits,
                        "cache_block_misses_rank": block_cache_misses,
                    })
            record = {
                "step": current_step,
                "training_action_loss": float(loss_tensor),
                "objective": cfg["model"]["decoder"],
                "seconds": elapsed,
                "step_seconds": step_seconds,
                "data_loading_seconds_rank": data_loading_seconds,
                "data_wait_seconds_rank": data_loading_seconds,
                "data_worker_load_seconds_rank": worker_load_seconds,
                "data_worker_pack_seconds_rank": worker_pack_seconds,
                "data_prefetch_workers_rank": loader.workers,
                "data_prefetch_capacity_rank": loader.prefetch_capacity,
                "examples": (current_step - start) * batch,
                "effective_batch": batch,
                "microbatch_size_rank": microbatch,
                "microbatches_per_update_rank": math.ceil(local_n / microbatch),
                "history_frames_mean_rank": sum(history_lengths) / local_n,
                "history_frames_max_rank": max(history_lengths),
                "history_leaves_per_update_rank": int(update_leaves),
                "history_context_tokens_mean_rank": float(context_tokens) / local_n,
                "examples_per_second": (current_step - start) * batch / elapsed,
                "allocated_gpu_hours": elapsed * allocated / 3600 if device.type == "cuda" else 0.0,
                "gpu_profile": cfg["profile"],
                "fine_leaves_processed_rank": int(records_seen),
                "learning_rate": optimizer.param_groups[0]["lr"],
                "gradient_norm_before_clip": float(grad_norm),
                "amp_scale": scaler.get_scale(),
                "amp_overflows_this_attempt": total_overflows,
                **feature_metrics,
                **cache_metrics,
                "gpu_peak_allocated_bytes_rank": torch.cuda.max_memory_allocated(device)
                if device.type == "cuda"
                else 0,
                "gpu_peak_reserved_bytes_rank": torch.cuda.max_memory_reserved(device)
                if device.type == "cuda"
                else 0,
                **process_memory(),
            }
            if rank == 0:
                if study:
                    record.update({
                        f"study_{row['dimension']}_{row['value']}_loss_rank": row["mean_expert_fm_loss"]
                        for row in summarize_training_rows(study_rows)
                        if row["dimension"] in ("task", "phase", "family", "flow_time", "allocation")
                    })
                with (directory / "metrics.jsonl").open("a") as stream:
                    stream.write(json.dumps(record) + "\n")
                print_json(record)
                tracker.log({f"train/{key}": value for key, value in record.items()}, step=current_step)
        if logging["attention_every"] and current_step % logging["attention_every"] == 0 and not stopped:
            progress.update("attention_diagnostics")
            attention.log(current_step)
            # Only rank zero runs inference probes. Keep other ranks out of the
            # next update while it observes the same completed optimizer state.
            if world > 1:
                torch.distributed.barrier()
        partial_stop = stopped and (steps is None or current_step < steps or rollout_due)
        if checkpoint_due and not partial_stop:
            progress.update("scene_diagnostics")
            scenes.log(current_step)
        if partial_stop:
            progress.update("checkpointed_partial")
            if rank == 0:
                tracker.summary({"training/completed_steps": current_step})
                atomic_json(
                    {
                        "status": "checkpointed_partial",
                        "step": current_step,
                        "checkpoint": str(directory / "last.pt"),
                        "continuation": continuation,
                    },
                    directory / "partial.json",
                )
            if world > 1:
                torch.distributed.destroy_process_group()
            return 75  # afterok dependencies must remain blocked
        step = current_step
    if world > 1:
        torch.distributed.destroy_process_group()
    if rollouts and not rollouts.finish(step):
        atomic_json({"status": "checkpointed_partial", "step": step, "pending_rollout": True,
                     "checkpoint": str(directory / "last.pt")}, directory / "partial.json")
        return 75
    if rank == 0:
        mark_complete(
            directory / "complete.json",
            completed_steps=steps,
            intended_steps=steps,
            checkpoint=directory / "last.pt",
            synthetic=data.synthetic,
        )
        (directory / "partial.json").unlink(missing_ok=True)
        elapsed = time.perf_counter() - started
        tracker.summary(
            {
                "training/completed_steps": steps,
                "training/seconds_including_diagnostics": elapsed,
                "training/allocated_gpu_hours_including_diagnostics": elapsed * allocated / 3600
                if device.type == "cuda"
                else 0.0,
                "training/gpu_peak_allocated_bytes_rank": torch.cuda.max_memory_allocated(device)
                if device.type == "cuda"
                else 0,
            }
        )
        tracker.summary(
            {"checkpoint/sha256": json.loads((directory / "complete.json").read_text())["checkpoint_sha256"]}
        )
    progress.update("complete", optimizer_steps_completed=steps)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--rollout-routers", action="store_true",
                        help="Run the matched random/5k/10k-router protocol for periodic student validation")
    fit_budget = parser.add_mutually_exclusive_group()
    fit_budget.add_argument("--router-fit-states", type=int, help="Fitting demonstration decisions per router panel")
    fit_budget.add_argument("--router-fit-labels", type=int, help="Exact candidate labels per router panel")
    parser.add_argument("--scratch-no-recompute", action="store_true",
                        help="Keep scratch encoder activations for backward to avoid recomputation")
    parser.add_argument("--stage", choices=["teacher", "compact", "router", "perceiver"])
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--resume")
    initialization.add_argument(
        "--fork-from", help="Start a separate matched teacher continuation from this complete training state"
    )
    parser.add_argument("--fork-sha256", help="Expected SHA256 of the immutable fork source checkpoint")
    parser.add_argument("--stop-file", default=os.environ.get("STMEM_STOP_FILE"))
    parser.add_argument(
        "--train-until-stopped",
        action="store_true",
        help="Resume a teacher without a step limit; retain its original LR decay then hold the final LR",
    )
    parser.add_argument(
        "--continue-to-step", type=int,
        help="Resume a completed compact run to this total step count, keeping its original final LR",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=positive_checkpoint_every,
        help="Save last.pt and a retained numbered checkpoint every N total optimizer updates; "
        "runtime-only override, safe to change on resume; stop and original candidate saves remain enabled",
    )
    parser.add_argument(
        "--prefetch-factor", type=positive_prefetch_factor,
        help="Upcoming CPU microbatches per worker; runtime-only override, safe to change on resume",
    )
    parser.add_argument(
        "--log-every",
        type=positive_log_every,
        help="Log scalar metrics every N optimizer updates; runtime-only override, safe to change on resume",
    )
    parser.add_argument(
        "--attention-every",
        type=nonnegative_attention_every,
        help="Fixed-scene attention probes every N optimizer updates (default 10; 0 disables); resume-safe",
    )
    parser.add_argument(
        "--progress-every-seconds",
        type=positive_progress_seconds,
        help="Policy-training wall-clock heartbeat interval for stdout/progress.jsonl (disabled by default)",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    stage = args.stage or cfg["stage"]
    cfg["stage"] = stage
    if args.train_until_stopped and (stage != "teacher" or not args.resume):
        parser.error("--train-until-stopped requires teacher training with --resume")
    if args.continue_to_step is not None:
        if stage != "compact" or not args.resume or args.train_until_stopped:
            parser.error("--continue-to-step requires compact training with --resume")
        if args.continue_to_step <= cfg["training"]["steps"]:
            parser.error("--continue-to-step must exceed the original optimizer-step budget")
    if (args.fork_from or args.fork_sha256) and stage != "teacher":
        parser.error("--fork-from and --fork-sha256 apply only to teacher training")
    if stage == "router":
        from stmem.training.routers import train_router

        if (args.rollout_routers or args.router_fit_states is not None
                or args.router_fit_labels is not None or args.scratch_no_recompute):
            parser.error("Specialist monitoring and encoder-recompute options are for compact policy training")

        if args.progress_every_seconds is not None:
            parser.error("--progress-every-seconds applies to teacher, compact and perceiver training")
        if args.attention_every is not None:
            parser.error("--attention-every applies to policy training, not router training")
        if args.checkpoint_every is not None:
            parser.error("--checkpoint-every applies to policy training, not router training")
        if args.prefetch_factor is not None:
            parser.error("--prefetch-factor applies to policy training, not router training")
        result = train_router(cfg, resume=args.resume, stop_file=args.stop_file, log_every=args.log_every)
    else:
        result = train_policy(
            cfg,
            stage,
            resume=args.resume,
            fork_from=args.fork_from,
            fork_sha256=args.fork_sha256,
            stop_file=args.stop_file,
            log_every=args.log_every,
            progress_every_seconds=args.progress_every_seconds,
            attention_every=args.attention_every,
            rollout_routers=args.rollout_routers,
            router_fit_states=args.router_fit_states,
            router_fit_labels=args.router_fit_labels,
            scratch_no_recompute=args.scratch_no_recompute,
            checkpoint_every=args.checkpoint_every,
            prefetch_factor=args.prefetch_factor,
            train_until_stopped=args.train_until_stopped,
            continue_to_step=args.continue_to_step,
        )
    raise SystemExit(result)


if __name__ == "__main__":
    main()
