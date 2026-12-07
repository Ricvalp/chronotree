"""Fit rollout routers against one immutable compact policy and train demonstrations."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import replace
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from stmem.config import dependency, digest, source_revision, uses_live_student_tokenizer
from stmem.data.cache import FrozenCache, episode_key
from stmem.data.hierarchy_cache import PAYLOAD_FIELDS, validate_hierarchy_cache
from stmem.evaluation.selection import PACKET_CANDIDATE_LIMIT, PACKET_MAX_COST
from stmem.evaluation.utility_router import LiveIndexedArchive, record_columns
from stmem.inspection.refinement_data import UtilityDataReader, episode_name, stable_seed
from stmem.inspection.refinement_measurements import _noise, draw_seed
from stmem.memory.hierarchy import Archive
from stmem.memory.streaming import encode_blocks
from stmem.memory.utility_routing import (
    build_scorer,
    candidate_features,
    feature_spec,
    propose_packets,
    query_features,
)
from stmem.models.action_flow import flow_sample, masked_mse
from stmem.training.checkpoints import atomic_json, atomic_save, file_sha256
from stmem.training.data import TrainingData
from stmem.training.label_objectives import policy_context
from stmem.training.packed_context import _take, columns_bank, flat_residual_columns
from stmem.training.runtime import load_policy, seed_all, validate_policy_config
from stmem.training.utility_routers import CHECKPOINT_SCHEMA, load_utility_router


ENDPOINTS = (5000, 10000)
DEFAULT_FIT_LABELS = 16_000


def fit_protocol(cfg):
    families = [key.upper() for key, weight in cfg["training"]["context_mix"].items() if weight]
    if len(families) != 1 or families[0] not in ("TREE", "FLAT"):
        raise ValueError("Periodic router needs a single TREE or FLAT student")
    options = cfg["training"]["periodic_rollouts"]
    if "router_fit_labels" in options:
        if "router_fit_states" in options:
            raise ValueError("Specify only one of router_fit_labels and router_fit_states")
        target = options["router_fit_labels"]
        if type(target) is not int or target < 1:
            raise ValueError("router_fit_labels must be a positive number of candidate labels")
        sampling = {"recipe": "periodic_expert_fm_matched_candidate_labels_v2", "fit_labels": target}
    else:
        # Older snapshots also omitted the implicit 256-decision default.
        states = options.get("router_fit_states", 256)
        if type(states) is not int or states < 1:
            raise ValueError("router_fit_states must be a positive number of train decisions")
        sampling = {"recipe": "periodic_expert_fm_completed_packet_v1", "fit_states": states}
    return {
        **sampling,
        "scope": "development",
        "reader": families[0],
        "seed": int(cfg["seed"]),
        "label_split_seed": cfg["labels"]["seed"],
        "label_fit_fraction": cfg["labels"]["split_fraction"],
        "budget": int(cfg["model"]["budget"]),
        "flow_steps": int(cfg["model"]["flow_steps"]),
        "execute_targets": int(options.get("execute_actions", 8)),
        "candidate_limit": PACKET_CANDIDATE_LIMIT,
        "packet_max_cost": PACKET_MAX_COST,
        "prefixes": 2,
        "discovery_draws": 4,
        "key_width": 128,
        "fit": {
            "objective": "regression",
            "batch": 256,
            "lr": 3e-4,
            "weight_decay": 0.01,
            "grad_clip": 1.0,
            "endpoints": list(ENDPOINTS),
        },
    }


def panel_candidates(archive, protocol, seed):
    """Two reproducible, gain-blind strata on a random reachable route."""
    reader, budget = protocol["reader"], protocol["budget"]
    start = archive.coarse(reader)["token_count"]
    target = min(budget, len(archive.leaves))
    if start > target:
        raise ValueError("Minimum reader representation exceeds the snapshot budget")
    if start == target:
        return []
    rng = random.Random(seed)
    route = archive.route(
        reader, budget, seed, mode=rng.choice(("local", "packet")), packet_size=protocol["packet_max_cost"]
    )
    strata = min(protocol["prefixes"], target - start)
    panels = []
    for i in range(strata):
        lo = start + i * (target - start) // strata
        hi = start + (i + 1) * (target - start) // strata
        base = archive.validate(route["contexts"][rng.randrange(lo, hi)])
        packets, _ = propose_packets(
            archive,
            base,
            budget,
            seed=seed,
            candidate_limit=protocol["candidate_limit"],
            packet_max_cost=protocol["packet_max_cost"],
        )
        panels.append((base, packets))
    return panels


@torch.no_grad()
def packet_labels(policy, item, histories, seeds):
    """Order is base then alternative banks; each uses exactly the same noise/action/time draws."""
    n = len(seeds)
    actions = item["target"].to(policy.device).expand(n, -1, -1)
    valid = item["valid"].to(policy.device).bool().expand_as(actions)
    if not valid.any():
        raise ValueError("Selected training decision has no valid expert action")
    noise, t = _noise(item, [{"seed": seed} for seed in seeds], policy.device)
    x, t, target, _ = flow_sample(actions, valid, policy.normalizer, noise=noise, time=t)
    context, bias = policy_context(policy, [item] * len(histories), histories)
    # Each context is adapted once. Decode all candidates at once for each common draw.
    losses = []
    for i in range(n):
        shape = (len(histories), -1, -1)
        prediction = policy.decoder(x[i : i + 1].expand(*shape), t[i].expand(len(histories)), context, bias)
        losses.append(
            masked_mse(
                prediction,
                target[i : i + 1].expand(*shape),
                valid[i : i + 1].expand(*shape),
                reduction="none",
            )
        )
    values = torch.stack(losses)
    gains = (values[:, :1] - values[:, 1:]).mean(0).cpu()
    if not torch.isfinite(gains).all():
        raise FloatingPointError("Nonfinite expert-FM gain in periodic router supervision")
    return gains


def cached_inputs(reader, state, protocol):
    """Read just the required TREE node payloads; FLAT shares one leaf read per state."""
    decision, group, archive = reader.archive(state)
    packed, width = reader.packed, reader.cfg["model"]["width"]
    encoded = packed.base_files.get(packed.cache_root / f"{state['task']}.h5")[
        episode_key(state["task"], state["episode_id"])
    ]

    def columns(rows, include_max=True):
        return packed._columns(group["nodes"], rows, include_max=include_max, index=archive.index)

    leaves = None

    def bank(context):
        nonlocal leaves
        context = archive.validate(context)
        if protocol["reader"] == "TREE":
            selected = columns(context["rows"], include_max=False)
        else:
            if leaves is None:
                leaves = columns(archive.leaves, include_max=False)
            selected = flat_residual_columns(leaves, *archive.flat_arrays(context))
        return columns_bank(selected, decision.clocks, width)

    item = {
        "target": decision.target.float(),
        "valid": decision.target_valid,
        "current_state": decision.state,
        "clocks": decision.clocks,
        "history_leaves": len(archive.leaves),
        "text": torch.from_numpy(packed._read(encoded["text"])).float(),
        "current": columns_bank(
            packed._columns(encoded["current"][str(state["decision_index"])]), decision.clocks, width
        ),
    }
    return item, archive, columns, bank


def live_inputs(policy, decision):
    width = policy.config["model"]["width"]
    # Keep one encoder block on the shared GPU at a time. Building thousands
    # of binary parents with individual CUDA kernels costs more than the sums.
    archive = Archive()
    for source, block_id, leaves, completed in encode_blocks(
        decision.conditioning, decision.execution_prefix, policy.encoder, policy.config["model"]["block_size"]
    ):
        if leaves and leaves[0].content_sum.device.type != "cpu":
            payload = {
                field: torch.stack([getattr(leaf, field) for leaf in leaves]).cpu()
                for field in PAYLOAD_FIELDS
            }
            leaves = [
                replace(leaf, **{field: values[i] for field, values in payload.items()})
                for i, leaf in enumerate(leaves)
            ]
        if completed:
            archive.add_block(leaves, block_id)
        else:
            archive.set_pending(source, leaves)
    evidence = policy.encode(decision, archive=archive)
    clocks = torch.tensor([evidence.clocks["conditioning"], evidence.clocks["execution"]])
    live = LiveIndexedArchive(evidence.archive, width, clocks)
    current = decision.current
    item = {
        "target": decision.target_chunk.float(),
        "valid": decision.target_valid,
        "current_state": torch.cat(
            [current.proprio, current.previous_action, torch.tensor([float(current.action_available)])]
        ),
        "clocks": clocks,
        "history_leaves": len(live.leaves),
        "text": evidence.text.detach().cpu().float(),
        "current": columns_bank(record_columns(evidence.current_records, width), clocks, width),
    }
    return item, live.archive, lambda rows: _take(live.columns, np.asarray(rows, dtype=np.int64)), live.bank


def _decision_groups(data, protocol):
    """Task-balanced targets and a deterministic fitting-only decision order."""
    label_budget = "fit_labels" in protocol
    total = protocol["fit_labels"] if label_budget else protocol["fit_states"]
    quotient, remainder = divmod(total, len(data.tasks))
    for slot, task in enumerate(data.tasks):
        target = quotient + int(slot < remainder)
        fitting = {i for i in data.by_task[task] if data.label_partition(i) == "train"}
        pool = [ref for ref in data.candidates[task] if ref[0] in fitting]
        rng = random.Random(stable_seed(protocol["seed"], "periodic_router_train_panel", task))
        if label_budget:
            rng.shuffle(pool)
        else:
            if target > len(pool):
                raise ValueError(f"{task} has {len(pool)} distinct train decisions, requested {target}")
            pool = rng.sample(pool, target)
        yield task, target, pool


def fitting_decisions(data, protocol):
    """Ordered decision pool. Label-quota collection stops as each task fills."""
    return [ref for _, _, refs in _decision_groups(data, protocol) for ref in refs]


def _decision_label_rows(policy, data, reader, protocol, episode_index, index, remaining):
    task, episode = episode_name(data, episode_index)
    if reader is None:
        decision = data.decision(episode_index, index)
        item, archive, columns, bank = live_inputs(policy, decision)
    else:
        state = {"task": task, "episode_id": episode, "decision_index": index, "episode_index": episode_index}
        item, archive, columns, bank = cached_inputs(reader, state, protocol)
    seed = stable_seed(protocol["seed"], task, episode, index, "periodic-router")
    panels = panel_candidates(archive, protocol, seed)
    if remaining is not None and panels:
        # Keep TREE and FLAT on the same decisions and prefix strata even when one
        # reader offers fewer alternatives. Only our own packets are encoded/scored.
        other = "FLAT" if protocol["reader"] == "TREE" else "TREE"
        other_panels = panel_candidates(archive, {**protocol, "reader": other}, seed)
        matched = []
        for (base, packets), (_, alternatives) in zip(panels, other_panels):
            n = min(len(packets), len(alternatives), remaining)
            if n:
                # The proposer emits candidates in seeded, source-balanced random order.
                matched.append((base, packets[:n]))
                remaining -= n
        panels = matched
    seeds = [draw_seed(protocol["seed"], task, episode, index, "discovery", i)
             for i in range(protocol["discovery_draws"])]
    kwargs = {"width": policy.config["model"]["width"], "budget": protocol["budget"]}
    for base, packets in panels:
        cost = packets[0]["cost"]
        background = bank(base)
        query = query_features(item["current"], item["text"], background, item["clocks"], packet_cost=cost, **kwargs)
        keys = candidate_features(columns([p["region"] for p in packets]), cost=cost, **kwargs)
        gains = packet_labels(policy, item, [background, *(bank(p["final"]) for p in packets)], seeds)
        yield query.expand(len(packets), -1), keys, gains


def _task_labels(policy, data, reader, protocol, task, target, pool):
    label_budget = "fit_labels" in protocol
    rows, references = [], []
    measured = count = 0
    for episode_index, index in pool:
        if label_budget and count == target:
            break
        references.append((episode_index, index))
        decision_rows = list(_decision_label_rows(
            policy, data, reader, protocol, episode_index, index, target - count if label_budget else None
        ))
        measured += bool(decision_rows)
        count += sum(len(gains) for _, _, gains in decision_rows)
        rows.extend(decision_rows)
        if len(references) == 1 or len(references) % 16 == 0:
            print(json.dumps({"phase": "router_labels", "task": task, "train_states_seen": len(references),
                              "states_with_candidates": measured, "contexts": len(rows),
                              "candidate_labels": count}), flush=True)
    if label_budget and count != target:
        raise ValueError(f"{task}: exhausted {len(pool)} distinct fitting decisions with {count}/{target} "
                         "requested matched candidate labels")
    columns = tuple(torch.cat(chunks).cpu() for chunks in zip(*rows))
    return {"columns": columns, "references": references, "measured": measured, "count": count,
            "contexts": len(rows)}


@torch.no_grad()
def collect_labels(policy, data, reader, protocol, *, progress_dir=None, fit_id=None):
    """Keep the original sampling order; a preempted fit resumes at the first unfinished task."""
    columns, references = [], []
    labels_by_task = {}
    measured = contexts = 0
    stop = os.environ.get("STMEM_STOP_FILE") if progress_dir is not None else None
    for slot, (task, target, pool) in enumerate(_decision_groups(data, protocol)):
        if stop and Path(stop).is_file():
            raise InterruptedError("Router labels interrupted at a task boundary")
        path = progress_dir / f"task_{slot:03d}.pt" if progress_dir is not None else None
        key = {"fit_id": fit_id, "task": task, "target": target}
        if path and path.is_file():
            part = torch.load(path, map_location="cpu", weights_only=False)
            if part["key"] != key:
                raise ValueError(f"Mismatched router labels: {path}")
        else:
            part = _task_labels(policy, data, reader, protocol, task, target, pool)
            if path:
                atomic_save({**part, "key": key}, path, keep_previous=False)
        if part["columns"]:
            columns.append(part["columns"])
        references.extend(part["references"])
        measured += part["measured"]
        contexts += part["contexts"]
        labels_by_task[task] = part["count"]
    if not columns:
        raise ValueError("Train decision panel contained no feasible packet refinements")
    counts = {
        "fit_decisions_sha256": digest(references),
        "states_drawn": len(references),
        "states_with_candidates": measured,
        "contexts": contexts,
        "candidate_labels": sum(labels_by_task.values()),
    }
    if "fit_labels" in protocol:
        counts["candidate_labels_by_task"] = labels_by_task
    return tuple(torch.cat(values) for values in zip(*columns)), counts


def fit(table, cfg, identity, output, device):
    """A single uninterrupted optimizer trajectory, with exactly two deployment endpoints."""
    p = identity["protocol"]
    options = p["fit"]
    seed_all(p["seed"])
    router = build_scorer(identity["feature_spec"]["width"], p["key_width"]).to(device)
    optimizer = torch.optim.AdamW(router.parameters(), lr=options["lr"], weight_decay=options["weight_decay"])
    query, candidate, gains = (value.to(device) for value in table)
    scale = max(float(gains.abs().median()), 1e-6)
    hashes = {}
    for step in range(1, max(options["endpoints"]) + 1):
        ids = torch.randint(len(gains), (options["batch"],), device=device)
        prediction = router(query[ids], candidate[ids])
        loss = F.smooth_l1_loss(prediction, gains[ids] / scale)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(router.parameters(), options["grad_clip"], error_if_nonfinite=True)
        optimizer.step()
        if step % 1000 == 0:
            print(json.dumps({"phase": "router_fit", "step": step, "loss": float(loss.detach())}), flush=True)
        if step in options["endpoints"]:
            state = {
                "schema": CHECKPOINT_SCHEMA,
                "stage": "router",
                "step": step,
                "model": router.state_dict(),
                "config": cfg,
                "identity": identity,
                "reader": p["reader"].lower(),
                "target": "packet",
                "feature_schema": identity["feature_spec"],
                "protocol": p,
                "utility_protocol": p,
                "target_scale": scale,
                "provenance": {
                    "compact": identity["student_sha256"],
                    "teacher": identity["teacher_sha256"],
                    "objective": "expert_masked_fm",
                    "credit_target": "packet",
                    "fit_objective": "regression",
                },
            }
            path = output / f"step_{step:08d}.pt"
            atomic_save(state, path, keep_previous=False)
            # Validate the production deployer, including checkpoint and reader binding.
            load_utility_router(
                path, expected_student_sha256=identity["student_sha256"], expected_reader=p["reader"]
            )
            hashes[str(step)] = file_sha256(path)
    return hashes


def run(config, checkpoint, output, *, device="cuda"):
    cfg = json.loads(Path(config).read_text())
    p = fit_protocol(cfg)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    checksum = file_sha256(checkpoint)
    policy, state = load_policy(checkpoint, device)
    validate_policy_config(state["config"], cfg)
    snapshot_cfg = state["config"]
    if state["stage"] != "compact" or fit_protocol(snapshot_cfg)["reader"] != p["reader"]:
        raise ValueError("Periodic fit requires a matched specialist student")
    if cfg["training"].get("student_initialization", "teacher") != snapshot_cfg["training"].get(
        "student_initialization", "teacher"
    ):
        raise ValueError("Periodic panel tokenizer initialization differs from the student checkpoint")
    provenance = state["provenance"]
    identity = {
        "schema": CHECKPOINT_SCHEMA,
        "reader": p["reader"],
        "target": "packet",
        "student_sha256": checksum,
        "teacher_sha256": provenance["dependencies"].get("teacher"),
        "student_step": state["step"],
        "source_sha256": source_revision()["source_sha256"],
        "data_sha256": provenance["data"],
        "protocol": p,
        "feature_spec": feature_spec(cfg["model"]["width"]),
        "synthetic_diagnostic": bool(cfg["data"].get("synthetic")),
    }
    del state
    receipt_path = output / "fit.json"
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if (
            receipt["status"] != "complete"
            or receipt["identity"] != identity
            or ("fit_labels" in p and receipt.get("labels", {}).get("candidate_labels") != p["fit_labels"])
            or any(
                file_sha256(output / f"step_{step:08d}.pt") != receipt["router_sha256"][str(step)]
                for step in ENDPOINTS
            )
        ):
            raise ValueError("Previous periodic router fit is incompatible or incomplete")
        return receipt
    policy.eval().requires_grad_(False)
    data = TrainingData(cfg)
    if data.identity != identity["data_sha256"]:
        raise ValueError("Router supervision dataset differs from the frozen student training data")
    with ExitStack() as stack:
        reader = None
        if not uses_live_student_tokenizer(snapshot_cfg):
            cache = FrozenCache(cfg, dependency(cfg, "teacher"), data)
            hroot = cfg["training"]["hierarchy_cache_root"]
            hierarchy = validate_hierarchy_cache(cache.root, hroot)
            deps = provenance["dependencies"]
            if (
                cache.identity["teacher_sha256"] != identity["teacher_sha256"]
                or digest(cache.manifest) != deps["cache"]
                or digest(hierarchy) != deps["hierarchy"]
            ):
                raise ValueError("Periodic router cache differs from the frozen student encoder evidence")
            reader = UtilityDataReader(data, cfg, cache.root, hroot)
            stack.callback(reader.close)
        parts = output / "label_parts"
        table, counts = collect_labels(policy, data, reader, p, progress_dir=parts,
                                       fit_id=digest(identity))
    del policy, data
    hashes = fit(table, cfg, identity, output, device)
    receipt = {
        "status": "complete",
        "identity": identity,
        "student_sha256": checksum,
        "router_sha256": hashes,
        "labels": counts,
    }
    atomic_json(receipt, receipt_path)
    for path in parts.glob("task_*.pt"):
        path.unlink()
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.config, args.checkpoint, args.output)), flush=True)


if __name__ == "__main__":
    main()
