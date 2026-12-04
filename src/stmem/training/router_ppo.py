"""Bounded synchronous PPO on packet choices; the action policy stays frozen.

Each round uses complete official TRAIN episodes collected by persistent actors
with one immutable behavior version. Returns are undiscounted terminal success.
No demonstrations, validation feedback or privileged observation features enter
an update. Greedy evaluation uses the ordinary utility packet controller.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path
import time

import torch

from stmem.training.checkpoints import atomic_copy, atomic_json, atomic_save, capture_rng, restore_rng, file_sha256
from stmem.training.runtime import load_checkpoint
from stmem.training.router_ppo_manifest import verify_manifest
from stmem.training.router_ppo_collect import ActorPool, CollectionInterrupted, transition_path
from stmem.training.router_ppo_core import (
    DEFAULT_OPTIONS, collate_transitions, initialize_actor_critic, make_ppo_checkpoint, update_ppo,
    load_ppo_router,
)
from stmem.tracking import RunTracker


def core_options(manifest):
    return {key: manifest["options"][key] for key in DEFAULT_OPTIONS}


def checkpoint_path(output, step):
    return Path(output) / f"update_{step:08d}.pt"


def batch_metrics(payloads):
    counts = Counter(item["result"]["status"] for item in payloads)
    per_task = {}
    for item in payloads:
        row = per_task.setdefault(item["episode"]["task"], {"episodes": 0, "successes": 0})
        row["episodes"] += 1
        row["successes"] += int(item["result"]["status"] == "success")
    return {
        "rollout/episodes": len(payloads), "rollout/success_rate": counts["success"] / len(payloads),
        "rollout/successes": counts["success"], "rollout/failures": counts["fail"],
        "rollout/timeouts": counts["timeout"],
        "rollout/packet_actions": sum(len(item["transitions"]) for item in payloads),
        "rollout/environment_steps": sum(item["result"].get("primitive_commands", 0) for item in payloads),
        **{f"rollout/tasks/{task}/success_rate": row["successes"] / row["episodes"]
           for task, row in per_task.items()},
    }


def write_checkpoint(model, optimizer, initial, manifest, output, step, generator, totals, metrics=None):
    state = make_ppo_checkpoint(
        model, optimizer, initial, manifest_id=manifest["experiment_id"],
        initial_router_sha256=manifest["dependencies"]["initial_router"]["sha256"], step=step,
        options=core_options(manifest),
        rng_state={"global": capture_rng(), "minibatch_generator": generator.get_state()},
    )
    state.update(source=manifest["source"], totals=deepcopy(totals), metrics=deepcopy(metrics),
                 rollout_resume_boundary="completed_optimizer_round; incomplete episodes replay same actor/seed")
    # Model/observation contract stays original; site paths are explicit current inputs.
    state["config"]["paths"] = deepcopy(manifest["configuration"]["paths"])
    target = checkpoint_path(output, step)
    if target.exists():
        raise ValueError(f"Refusing to overwrite an immutable PPO round: {target}")
    atomic_save(state, target, keep_previous=False)
    atomic_copy(target, Path(output) / "last.pt", immutable=False)
    return target


def restore_training(model, optimizer, state, manifest, generator):
    if (state.get("ppo_manifest_id") != manifest["experiment_id"]
            or state.get("ppo_options") != core_options(manifest)
            or state.get("initialization", {}).get("router_sha256") != manifest["dependencies"]["initial_router"]["sha256"]):
        raise ValueError("PPO resume changed its experiment or optimizer protocol")
    model.actor.load_state_dict(state["model"], strict=True)
    model.critic.load_state_dict(state["critic"], strict=True)
    if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
        raise ValueError("Nonfinite PPO actor or critic in resume checkpoint")
    optimizer.load_state_dict(state["optimizer"])
    restore_rng(state["rng_state"]["global"])
    generator.set_state(state["rng_state"]["minibatch_generator"].cpu())
    return state["step"], deepcopy(state["totals"])


def record_metrics(output, metrics):
    """The checkpoint is authoritative if interrupted between commit and logging."""
    step = metrics["ppo/update"]
    path = output / "metrics" / f"update_{step:08d}.json"
    if path.exists() and json.loads(path.read_text()) != metrics:
        raise ValueError("PPO round metrics differ from the committed checkpoint")
    atomic_json(metrics, path)
    # One row per durable round; rebuilding also repairs an interrupted append.
    rows = [json.loads(p.read_text()) for p in sorted((output / "metrics").glob("update_*.json"))]
    temp = output / "metrics.jsonl.tmp"
    temp.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))
    os.replace(temp, output / "metrics.jsonl")


def train(manifest_path, output, *, resume=False, stop_file=None, device="cuda:0", pool_factory=ActorPool):
    manifest_path, output = Path(manifest_path).resolve(), Path(output).resolve()
    manifest = verify_manifest(manifest_path)
    if output != manifest_path.parent:
        raise ValueError("PPO output must own its immutable manifest")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".training.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _train_locked(manifest_path, output, manifest, resume=resume, stop_file=stop_file,
                             device=device, pool_factory=pool_factory)


def _train_locked(manifest_path, output, manifest, *, resume, stop_file, device, pool_factory):
    opts, deps = manifest["options"], manifest["dependencies"]
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    if str(device).startswith("cuda"):
        torch.cuda.set_device(device)
    from stmem.training.runtime import seed_all
    seed_all(opts["seed"])
    model, initial = initialize_actor_critic(deps["initial_router"]["path"], deps["student"]["sha256"],
                                            opts["reader"], device)
    model.requires_grad_(True)
    optimizer = torch.optim.Adam(model.parameters(), lr=opts["lr"])
    generator = torch.Generator(device="cpu").manual_seed(opts["seed"])
    cfg = deepcopy(manifest["configuration"])
    if not cfg.get("tracking", {}).get("enabled", True) or os.environ.get("WANDB_MODE") == "disabled":
        raise ValueError("PPO training requires W&B online or offline logging")
    checkpoints = sorted(output.glob("update_[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9].pt"))
    start, totals = 0, {"episodes": 0, "environment_steps": 0, "packet_actions": 0, "allocated_gpu_seconds": 0.}
    if checkpoints:
        if not resume:
            raise ValueError("PPO checkpoints exist; explicitly resume this experiment")
        latest = checkpoints[-1]
        _, state = load_ppo_router(latest, expected_student_sha256=deps["student"]["sha256"],
                                   expected_teacher_sha256=initial["identity"]["teacher_sha256"],
                                   expected_reader=opts["reader"])
        if state["step"] != int(latest.stem.split("_")[1]):
            raise ValueError("PPO round filename differs from its checkpoint step")
        start, totals = restore_training(model, optimizer, state, manifest, generator)
        atomic_copy(latest, output / "last.pt", immutable=False)
        if state.get("metrics"):
            record_metrics(output, state["metrics"])
    else:
        latest = write_checkpoint(model, optimizer, initial, manifest, output, 0, generator, totals)
    if start > opts["updates"]:
        raise ValueError("PPO checkpoint is beyond the declared endpoint")
    if (output / "complete.json").exists():
        receipt = json.loads((output / "complete.json").read_text())
        if (receipt.get("experiment_id") != manifest["experiment_id"] or start != opts["updates"]
                or receipt.get("checkpoint_sha256") != file_sha256(output / "last.pt")):
            raise ValueError("PPO completion receipt changed")
        return receipt
    pool = None
    invocation_start = time.monotonic()
    try:
        with RunTracker(cfg, output, job_type="router-ppo", name=f"{output.name}-{opts['reader'].lower()}",
                        metadata={"ppo_manifest": manifest, "resume_update": start,
                                  "metric_scope": "stochastic on-policy training success; not validation"},
                        resume=resume or start > 0) as tracker:
            tracker.log({"ppo/update": start, "rollout/episodes_total": totals["episodes"]}, step=start)
            for update in range(start + 1, opts["updates"] + 1):
                if stop_file and Path(stop_file).exists():
                    tracker.finish(status="checkpointed_partial", exit_code=75)
                    raise CollectionInterrupted()
                if pool is None:
                    pool = pool_factory(manifest_path, output)
                collected_start = time.monotonic()

                def progress(done, planned):
                    row = {"event": "ppo_collection_progress", "update": update,
                           "completed": done, "planned": planned,
                           "seconds": time.monotonic() - collected_start}
                    atomic_json(row, output / "progress.json")
                    print(json.dumps(row), flush=True)
                    tracker.log({"collection/update": update, "collection/completed_episodes": done,
                                 "collection/planned_episodes": planned, "collection/seconds": row["seconds"]},
                                step=update)

                try:
                    payloads = pool.collect(update, latest, stop_file=stop_file, progress=progress)
                except CollectionInterrupted:
                    tracker.finish(status="checkpointed_partial", exit_code=75)
                    raise
                metrics = batch_metrics(payloads)
                metrics["timing/collection_seconds"] = time.monotonic() - collected_start
                transitions = [row for item in payloads for row in item["transitions"]]
                update_started = time.monotonic()
                if transitions:
                    batch = collate_transitions(transitions)
                    metrics.update({"ppo/buffer_tensor_bytes": sum(t.numel() * t.element_size() for t in batch.values()),
                                    "ppo/transitions": len(transitions),
                                    "ppo/mean_candidates": float(batch["mask"].sum(1).float().mean()),
                                    "ppo/max_candidates": int(batch["mask"].sum(1).max())})
                    # Snapshot the likelihoods for the exact stored candidate pools;
                    # a stale/wrong actor cannot silently become an off-policy batch.
                    from stmem.training.router_ppo_core import behavior_logprob_error
                    error = behavior_logprob_error(model, batch, temperature=opts["temperature"])
                    if error > 2e-4:
                        raise ValueError(f"PPO behavior log-probabilities do not replay: {error}")
                    metrics["ppo/behavior_logprob_max_error"] = error
                    metrics.update({f"ppo/{key}": value for key, value in
                                    update_ppo(model, optimizer, batch, core_options(manifest), generator).items()})
                    del batch
                else:
                    metrics["ppo/no_routing_choices"] = 1
                metrics["timing/update_seconds"] = time.monotonic() - update_started
                for key, metric in (("episodes", "rollout/episodes"), ("packet_actions", "rollout/packet_actions"),
                                    ("environment_steps", "rollout/environment_steps")):
                    totals[key] += metrics[metric]
                totals["allocated_gpu_seconds"] += (time.monotonic() - invocation_start) * opts["num_gpus"]
                invocation_start = time.monotonic()
                metrics.update({"ppo/update": update, "rollout/episodes_total": totals["episodes"],
                                "compute/allocated_gpu_hours": totals["allocated_gpu_seconds"] / 3600,
                                "rollout/environment_steps_total": totals["environment_steps"]})
                latest = write_checkpoint(model, optimizer, initial, manifest, output, update, generator, totals, metrics)
                record_metrics(output, metrics)
                tracker.log(metrics, step=update)
                tracker.checkpoint(latest, step=update)
                tracker.summary({"ppo/updates_completed": update, "ppo/episodes_completed": totals["episodes"]})
                # Preserve outcomes and trajectory hashes, bound feature storage to
                # one collection round. Incomplete rounds are never removed.
                if not opts.get("retain_rollouts", False):
                    for item in payloads:
                        transition_path(output, update, item["episode"]["slot"]).unlink()
                del payloads, transitions
            result = {"status": "complete", "experiment_id": manifest["experiment_id"],
                      "updates_completed": opts["updates"], "planned_updates": opts["updates"],
                      "checkpoint": "last.pt",
                      "checkpoint_sha256": file_sha256(output / "last.pt"), "totals": totals}
            atomic_json(result, output / "complete.json")
            (output / "partial.json").unlink(missing_ok=True)
            tracker.summary({"ppo/status": "complete", "ppo/checkpoint_sha256": result["checkpoint_sha256"]})
            return result
    except CollectionInterrupted:
        state = load_checkpoint(output / "last.pt")
        result = {"status": "checkpointed_partial", "experiment_id": manifest["experiment_id"],
                  "updates_completed": state["step"], "planned_updates": opts["updates"],
                  "checkpoint": "last.pt", "checkpoint_sha256": file_sha256(output / "last.pt")}
        atomic_json(result, output / "partial.json")
        return result
    finally:
        if pool is not None:
            pool.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-file", type=Path, default=os.environ.get("STMEM_STOP_FILE"))
    args = parser.parse_args(argv)
    result = train(args.manifest, args.output, resume=args.resume, stop_file=args.stop_file)
    print(json.dumps(result, indent=2), flush=True)
    return 75 if result["status"] == "checkpointed_partial" else 0


if __name__ == "__main__":
    raise SystemExit(main())
