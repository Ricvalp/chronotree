#!/usr/bin/env python3
"""Fresh-noise reliability of fixed expert-FM packet labels; never trains a policy.

Run with the original pilot's frozen src on PYTHONPATH. This standalone script
is separately hashed, so an old study's source guard is never disabled.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import signal
import time

import numpy as np

SCHEMA = "utility_label_reliability_v1"
EPSILON = 1e-4
EXTENSION = "reliability_extension"
CONFIRMATION = "reliability_confirmation"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def seal(value):
    result = deepcopy(value)
    result.pop("content_sha256", None)
    result["content_sha256"] = digest(result)
    return result


def checked_json(path):
    value = read_json(path)
    if seal(value) != value:
        raise ValueError(f"Diagnostic checksum changed: {path}")
    return value


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.partial")
    with temporary.open("w") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


@contextmanager
def lock(path, *, blocking=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        yield


def select_states(states, inventory, count, seed):
    """Gain-blind task balance, then episode round robin; fit states only."""
    pools = defaultdict(lambda: defaultdict(list))
    tasks = sorted({s["task"] for s in states if s["partition"] == "fit"})
    for state in states:
        if state["partition"] == "fit" and inventory[state["state_id"]]["contexts"]:
            pools[state["task"]][state["episode_id"]].append(state)
    if not tasks or count < len(tasks):
        raise ValueError("Reliability subset must cover every fitting task")
    selected = {}
    for task_index, task in enumerate(tasks):
        rng = random.Random(int(digest([seed, task, "subset"])[:16], 16))
        episodes = sorted(pools[task])
        rng.shuffle(episodes)
        for episode in episodes:
            pools[task][episode].sort(key=lambda s: s["state_id"])
            rng.shuffle(pools[task][episode])
        candidates = [pools[task][ep][index]
                      for index in range(max((len(v) for v in pools[task].values()), default=0))
                      for ep in episodes if index < len(pools[task][ep])]
        needed = count // len(tasks) + (task_index < count % len(tasks))
        if len(candidates) < needed:
            raise ValueError(f"{task}: fewer than {needed} eligible fitting states; no replacement")
        selected[task] = candidates[:needed]
    return [selected[task][index] for index in range(max(map(len, selected.values())))
            for task in tasks if index < len(selected[task])]


def fresh_draws(state, seed):
    from stmem.inspection.refinement_measurements import draw_plan

    return [row for row in draw_plan(seed, state["task"], state["episode_id"], state["decision_index"],
                                    extra_banks={EXTENSION: 12, CONFIRMATION: 16})
            if row["bank"] in (EXTENSION, CONFIRMATION)]


def measurement_draws(state, seed, protocol):
    from stmem.inspection.refinement_measurements import draw_plan

    original = draw_plan(protocol["seed"], state["task"], state["episode_id"], state["decision_index"],
                         discovery=protocol["discovery_draws"], confirmation=protocol["confirmation_draws"])
    return [draw for draw in original if draw["bank"] == "discovery"] + fresh_draws(state, seed)


def panel_contract(panel):
    # Measured walltime is neither a context identity nor an input to selection.
    return {key: value for key, value in panel.items() if key not in ("construction_costs", "array_prefix")}


def verify_replay(recorded, replay):
    if ([panel_contract(p) for p in recorded["contexts"]]
            != [panel_contract(p) for p in replay["panels"]]
            or recorded["exclusions"] != replay["exclusions"]):
        raise ValueError("Replayed contexts/candidates/prefixes differ from the original labels")


def nested_metrics(original, extension, confirmation, candidate_ids, *, prefix_confirmation=None):
    """Full-H16 discovery selects; independent confirmation never selects."""
    original, extension, confirmation = [np.asarray(v, dtype=np.float64)
                                         for v in (original, extension, confirmation)]
    count = len(candidate_ids)
    if (count < 1 or len(set(candidate_ids)) != count
            or original.shape != (count, 4) or extension.shape != (count, 12)
            or confirmation.shape != (count, 16)
            or not all(np.isfinite(v).all() for v in (original, extension, confirmation))):
        raise ValueError("Expected finite candidate-by-draw arrays with 4/12/16 draws")
    if prefix_confirmation is not None:
        prefix_confirmation = np.asarray(prefix_confirmation, dtype=np.float64)
        if prefix_confirmation.shape != confirmation.shape or not np.isfinite(prefix_confirmation).all():
            raise ValueError("Executed-prefix confirmation shape/values differ")
    outcomes = confirmation.mean(1)
    prefixes = None if prefix_confirmation is None else prefix_confirmation.mean(1)
    left, right = np.triu_indices(count, 1)
    cs = np.where(np.abs(outcomes[left] - outcomes[right]) <= EPSILON, 0,
                  np.sign(outcomes[left] - outcomes[right]))
    joined = np.concatenate((original, extension), axis=1)
    results = {}
    for draws in (4, 8, 16):
        estimates = joined[:, :draws].mean(1)
        # Match the existing utility-router chooser. EPSILON describes pair
        # reliability; it must not change which deployed decision we evaluate.
        chosen = np.flatnonzero(estimates == estimates.max())
        ds = np.where(np.abs(estimates[left] - estimates[right]) <= EPSILON, 0,
                      np.sign(estimates[left] - estimates[right]))
        decisive = (ds != 0) & (cs != 0)
        actual = float(outcomes[chosen].mean())
        random_gain = float(outcomes.mean())
        result = {
            "discovery_draws": draws, "discovery_mean_gains": estimates.tolist(),
            "selected_candidate_ids": [candidate_ids[i] for i in chosen],
            "selected_confirmation_gain": actual,
            "random_confirmation_gain": random_gain,
            "selected_minus_random_confirmation_gain": actual - random_gain,
            "confirmation_max_gain_descriptive_only": float(outcomes.max()),
            "regret_to_confirmation_max_descriptive_only": float(outcomes.max()) - actual,
            "discovery_all_near_tied": bool(estimates.max() - estimates.min() <= EPSILON),
            "discovery_all_negative": bool(np.all(estimates < -EPSILON)),
            "candidate_pairs": len(left), "decisive_pairs_both_banks": int(decisive.sum()),
            "pair_order_agreement_decisive": float(np.mean(ds[decisive] == cs[decisive])) if decisive.any() else None,
            "pair_order_agreement_three_way": float(np.mean(ds == cs)) if len(left) else None,
            "discovery_tied_pair_fraction": float(np.mean(ds == 0)) if len(left) else None,
            "confirmation_tied_pair_fraction": float(np.mean(cs == 0)) if len(left) else None,
        }
        if prefixes is not None:
            result.update(selected_prefix_confirmation_gain=float(prefixes[chosen].mean()),
                          random_prefix_confirmation_gain=float(prefixes.mean()),
                          selected_minus_random_prefix_confirmation_gain=float(prefixes[chosen].mean() - prefixes.mean()))
        results[str(draws)] = result
    return results


def numerical_control(archived, replayed):
    archived, replayed = np.asarray(archived, dtype=float), np.asarray(replayed, dtype=float)
    if archived.shape != replayed.shape or archived.ndim != 2 or not archived.size:
        raise ValueError("Numerical control needs matching candidate-by-draw arrays")
    if not np.isfinite(archived).all() or not np.isfinite(replayed).all():
        raise ValueError("Numerical control contains nonfinite gains")
    difference = replayed - archived
    old, new = archived.mean(1), replayed.mean(1)
    return {"max_abs_gain_difference": float(np.abs(difference).max()),
            "gain_difference_rmse": float(np.sqrt(np.mean(difference ** 2))),
            "max_abs_mean_gain_difference": float(np.abs(new - old).max()),
            "exceeds_numerical_tolerance": bool(np.abs(difference).max() > EPSILON),
            "exact_max_choice_changed": bool(not np.array_equal(old == old.max(), new == new.max())),
            "tolerance": EPSILON,
            "note": "Same four discovery seeds; descriptive numerical replay control, not new independent evidence."}


def context_results(recorded, arrays, fresh_rows, draws):
    lookup = {(row["context_id"], row["bank"], row["draw_index"]): row for row in fresh_rows}
    if len(lookup) != len(fresh_rows):
        raise ValueError("Repeated fresh context/draw measurement")
    result = []
    for panel in recorded["contexts"]:
        prefix = panel["array_prefix"]
        original_banks = arrays[prefix + "draw_bank"]
        discovery = original_banks == "discovery"
        if int(discovery.sum()) != 4:
            raise ValueError("This comparison requires the original four discovery draws")
        original = (arrays[prefix + "background_loss"][None, discovery]
                    - arrays[prefix + "packet_loss"][:, discovery])
        def gains(bank, field):
            rows = [draw for draw in draws if draw["bank"] == bank]
            return np.asarray([[lookup[panel["base"], bank, d["draw_index"]][field]
                                - lookup[candidate["packet"], bank, d["draw_index"]][field]
                                for d in rows] for candidate in panel["candidates"]])
        extension = gains(EXTENSION, "expert_full")
        replayed = gains("discovery", "expert_full")
        confirmation = gains(CONFIRMATION, "expert_full")
        prefix_confirmation = gains(CONFIRMATION, "expert_prefix")
        ids = [candidate["candidate_id"] for candidate in panel["candidates"]]
        result.append({"reader": panel["reader"], "context_id": panel["context_id"],
                       "candidate_ids": ids, "packet_cost": panel["packet_cost"],
                       "background_count": panel["background_count"], "prefix_stratum": panel["prefix_stratum"],
                       "archived_discovery_gains": original.tolist(), "replayed_discovery_gains": replayed.tolist(),
                       "numerical_replay": numerical_control(original, replayed), "extension_gains": extension.tolist(),
                       "confirmation_gains": confirmation.tolist(),
                       "prefix_confirmation_gains": prefix_confirmation.tolist(),
                       "comparisons": nested_metrics(replayed, extension, confirmation, ids,
                                                     prefix_confirmation=prefix_confirmation)})
    return result


def verified_label_inventory(loader, labels, progress):
    """The original frozen pilot may predate the optional progress callback."""
    if "progress" in inspect.signature(loader).parameters:
        return loader(labels, progress=progress)
    result = loader(labels)
    progress(len(result["states"]), len(result["states"]))
    return result


def prepare_manifest(args):
    from stmem.config import digest as source_digest
    from stmem.training.utility_router_study import verify_study
    from stmem.training.utility_router_data import label_identity, labels_identity

    print(json.dumps({"event": "reliability_startup", "phase": "verify_study", "study": str(args.study)}), flush=True)
    study = verify_study(args.study)
    if study["protocol"]["discovery_draws"] != 4:
        raise ValueError("Nested comparison is declared for four original discovery draws")
    labels = args.study.resolve().parent / "labels"
    label_header = read_json(labels / "identity.json")
    if label_header != label_identity(study, study["protocol"]["workers"]):
        raise ValueError("Existing labels differ from the exact frozen study")
    source_files = [labels / "identity.json", *[labels / f"worker_{i}.json" for i in range(label_header["workers"])]]
    request = {"study_path": str(args.study.resolve()), "study_sha256": file_hash(args.study),
               "experiment_id": study["experiment_id"], "script_sha256": file_hash(__file__),
               "states": args.states, "seed": args.seed, "workers": args.workers,
               "batch_size": args.batch_size, "precision": study["protocol"].get("precision", "fp32"),
               "label_receipts": {str(path): file_hash(path) for path in source_files},
               "epsilon": EPSILON, "sizes": [4, 8, 16], "extension_draws": 12,
               "confirmation_draws": 16, "primary_discovery": "replayed_original4_plus_fresh_extension",
               "selection": "exact_max_uniform_ties", "context_batching": "all_original_contexts_original_order"}
    path = args.output / "manifest.json"
    with lock(args.output / "manifest.lock", blocking=True):
        if path.exists():
            manifest = checked_json(path)
            if manifest["request"] != request:
                raise ValueError("Diagnostic inputs/options changed; choose a fresh output directory")
            return manifest, study, label_header
        print(json.dumps({"event": "reliability_startup", "phase": "verify_complete_labels"}), flush=True)
        def progress(count, total):
            if count == 1 or count % 128 == 0 or count == total:
                print(json.dumps({"event": "reliability_startup", "phase": "verify_complete_labels",
                                  "checked_states": count, "total_states": total}), flush=True)
        bound = verified_label_inventory(labels_identity, labels, progress)
        selected = select_states(study["states"], bound["states"], args.states, args.seed)
        manifest = seal({"schema": SCHEMA, "request": request,
                         "student": study["student"], "dependencies": study["dependencies"],
                         "source": study["source"], "data_identity": study["data_identity"],
                         "label_dataset_sha256": bound["dataset_sha256"],
                         "label_identity_sha256": source_digest(label_header),
                         "states": selected,
                         "inputs": {state["state_id"]: bound["states"][state["state_id"]] for state in selected},
                         "draws": {state["state_id"]: measurement_draws(state, args.seed, study["protocol"])
                                   for state in selected},
                         "scope": "fit-only fixed contexts, conditional noise reliability; no training or simulator success"})
        atomic_json(path, manifest)
    return manifest, study, label_header


def read_result(output, state, manifest):
    path = Path(output) / "states" / f"{state['state_id']}.json"
    row = checked_json(path)
    if (row["schema"] != SCHEMA or row["manifest_sha256"] != manifest["content_sha256"]
            or row["state"] != state or row["draws"] != manifest["draws"][state["state_id"]]):
        raise ValueError("Completed diagnostic state identity changed")
    return row


def measure(args):
    from stmem.inspection.refinement_data import UtilityDataReader
    from stmem.inspection.refinement_measurements import action_mask_summary, evaluate_state, draw_plan
    from stmem.training.data import TrainingData
    from stmem.training.label_experiment import validate_models
    from stmem.training.runtime import load_policy
    from stmem.training.utility_router_data import read_state, _validate_arrays, reachable_panels
    from stmem.tracking import RunTracker

    started = time.monotonic()
    stop = False
    def request_stop(*_):
        nonlocal stop
        stop = True
    previous_signals = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1)}
    reader = None
    try:
        manifest, study, label_header = prepare_manifest(args)
        selected = manifest["states"][args.worker_index::args.workers]
        receipt_path = args.output / f"worker_{args.worker_index}.json"
        with lock(args.output / f"worker_{args.worker_index}.lock"):
            receipt = {"schema": SCHEMA, "manifest_sha256": manifest["content_sha256"],
                       "worker_index": args.worker_index, "planned_state_ids": [s["state_id"] for s in selected],
                       "completed_state_ids": [], "states": {}, "status": "running"}
            cfg = deepcopy(study["configuration"])
            cfg.setdefault("tracking", {}).update(enabled=True, project="chronotree-routers")
            cfg.setdefault("paths", {})["run_root"] = str(args.output.resolve())
            old_project = os.environ.get("WANDB_PROJECT")
            os.environ["WANDB_PROJECT"] = "chronotree-routers"
            try:
                with RunTracker(cfg, args.output / "tracking" / f"worker_{args.worker_index}",
                                job_type="utility_label_reliability", name=f"utility-reliability-{args.worker_index}",
                                metadata={"manifest_sha256": manifest["content_sha256"], "states": len(selected)},
                                resume=receipt_path.exists()) as tracker:
                    models = None
                    for state in selected:
                        if stop or time.monotonic() - started >= args.max_hours * 3600:
                            break
                        path = args.output / "states" / f"{state['state_id']}.json"
                        if path.exists():
                            row = read_result(args.output, state, manifest)
                        else:
                            labels = args.study.resolve().parent / "labels"
                            expected = manifest["inputs"][state["state_id"]]
                            original_path = labels / "states" / f"{state['state_id']}.json"
                            if file_hash(original_path) != expected["json_sha256"]:
                                raise ValueError("Original state metadata changed")
                            recorded, arrays = read_state(labels, state, label_header)
                            _validate_arrays(recorded, arrays, label_header)
                            if recorded["npz_sha256"] != expected["npz_sha256"]:
                                raise ValueError("Original state payload changed")
                            original_draws = draw_plan(study["protocol"]["seed"], state["task"], state["episode_id"],
                                                       state["decision_index"], discovery=4,
                                                       confirmation=study["protocol"]["confirmation_draws"])
                            draws = manifest["draws"][state["state_id"]]
                            if recorded["draws"] != original_draws or ({d["seed"] for d in draws if d["bank"] != "discovery"}
                                                                   & {d["seed"] for d in original_draws}):
                                raise ValueError("Original or fresh draw identities are not independent")
                            for panel in recorded["contexts"]:
                                prefix = panel["array_prefix"]
                                if (arrays[prefix + "draw_bank"].tolist() != [d["bank"] for d in original_draws]
                                        or arrays[prefix + "draw_seeds"].tolist() != [d["seed"] for d in original_draws]):
                                    raise ValueError("Archived loss columns do not match the recorded noise draws")
                            if models is None:
                                print(json.dumps({"event": "reliability_startup", "phase": "load_frozen_models",
                                                  "worker": args.worker_index}), flush=True)
                                teacher, ts = load_policy(study["dependencies"]["teacher"], args.device)
                                student, ss = load_policy(study["student"]["checkpoint"], args.device)
                                validate_models(cfg, teacher, ts, student, ss)
                                for model in (teacher, student):
                                    model.freeze_encoders()
                                    model.eval().requires_grad_(False)
                                models = teacher, student
                                print(json.dumps({"event": "reliability_startup", "phase": "catalog_and_cache",
                                                  "worker": args.worker_index}), flush=True)
                                data = TrainingData(cfg)
                                if data.identity != study["data_identity"]:
                                    raise ValueError("Diagnostic data differs from the frozen study")
                                reader = UtilityDataReader(data, cfg, study["dependencies"]["encoded"],
                                                           study["dependencies"]["hierarchy"])
                            _, _, archive = reader.archive(state)
                            replay = reachable_panels(archive, state, study["protocol"])
                            verify_replay(recorded, replay)
                            # Preserve original batches/context order, including
                            # first-move/control contexts, for numerical replay.
                            item, contexts = reader.prepare(state, replay["contexts"])
                            if not action_mask_summary(item)["full_horizon"]:
                                raise ValueError("Reliability state has an incomplete action horizon")
                            result = evaluate_state(*models, item, contexts, draws,
                                                    teacher_hash=study["dependencies"]["teacher_sha256"],
                                                    student_hash=study["student"]["sha256"],
                                                    precision=manifest["request"]["precision"],
                                                    compact_batch_size=args.batch_size,
                                                    prefix_targets=study["protocol"]["execute_targets"])
                            row = seal({"schema": SCHEMA, "manifest_sha256": manifest["content_sha256"],
                                        "state": state, "draws": draws, "fresh_losses": result["rows"],
                                        "contexts": context_results(recorded, arrays, result["rows"], draws),
                                        "timings": result["timings"]})
                            atomic_json(path, row)
                        receipt["completed_state_ids"].append(state["state_id"])
                        receipt["states"][state["state_id"]] = file_hash(path)
                        receipt.update(completed=len(receipt["completed_state_ids"]), planned=len(selected),
                                       elapsed_seconds=time.monotonic() - started)
                        atomic_json(receipt_path, seal(receipt))
                        tracker.log({"reliability/states_completed": receipt["completed"],
                                     "reliability/states_planned": len(selected),
                                     "reliability/elapsed_seconds": receipt["elapsed_seconds"]}, step=receipt["completed"])
                        print(json.dumps({"event": "reliability_progress", "worker": args.worker_index,
                                          "completed": receipt["completed"], "planned": len(selected)}), flush=True)
                    receipt.update(status="complete" if len(receipt["completed_state_ids"]) == len(selected) else "partial",
                                   completed=len(receipt["completed_state_ids"]), planned=len(selected),
                                   elapsed_seconds=time.monotonic() - started)
                    atomic_json(receipt_path, seal(receipt))
                    tracker.summary({"status": receipt["status"], "states": receipt["completed"]})
            except BaseException as error:
                receipt.update(status="failed", error=f"{type(error).__name__}: {error}")
                atomic_json(receipt_path, seal(receipt))
                raise
            finally:
                if old_project is None:
                    os.environ.pop("WANDB_PROJECT", None)
                else:
                    os.environ["WANDB_PROJECT"] = old_project
        return receipt
    finally:
        if reader is not None:
            reader.close()
        for sig, old in previous_signals.items():
            signal.signal(sig, old)


def balanced_mean(rows, key):
    """Average contexts within decisions, decisions within episodes, then tasks."""
    states = defaultdict(list)
    for row in rows:
        if row[key] is not None:
            states[row["task"], row["episode_id"], row["state_id"]].append(float(row[key]))
    episodes = defaultdict(list)
    for (task, episode, _), values in states.items():
        episodes[task, episode].append(float(np.mean(values)))
    tasks = defaultdict(list)
    for (task, _), values in episodes.items():
        tasks[task].append(float(np.mean(values)))
    return {"mean": float(np.mean([np.mean(v) for v in tasks.values()])) if tasks else None,
            "contexts_included": sum(len(v) for v in states.values()), "contexts_total": len(rows),
            "states_included": len(states), "episodes_included": len(episodes), "tasks_included": len(tasks)}


def build_report(output, manifest):
    """Read committed state files only; incomplete worker coverage stays partial."""
    output = Path(output)
    rows, missing, receipts, controls = [], [], [], []
    complete = True
    for worker in range(manifest["request"]["workers"]):
        planned = [s["state_id"] for s in manifest["states"][worker::manifest["request"]["workers"]]]
        path = output / f"worker_{worker}.json"
        if not path.exists():
            complete = False
            receipts.append({"worker": worker, "status": "missing"})
            continue
        receipt = checked_json(path)
        if (receipt["manifest_sha256"] != manifest["content_sha256"] or receipt["worker_index"] != worker
                or receipt["planned_state_ids"] != planned
                or receipt["completed_state_ids"] != planned[:len(receipt["completed_state_ids"])]
                or set(receipt["states"]) != set(receipt["completed_state_ids"])):
            raise ValueError("Worker receipt does not match diagnostic state assignment")
        for state_id, expected in receipt["states"].items():
            if file_hash(output / "states" / f"{state_id}.json") != expected:
                raise ValueError("Committed diagnostic state changed after receipt")
        finished = receipt["status"] == "complete" and receipt["completed_state_ids"] == planned
        complete = complete and finished
        receipts.append({"worker": worker, "status": receipt["status"]})
    for state in manifest["states"]:
        if not (output / "states" / f"{state['state_id']}.json").exists():
            missing.append(state["state_id"])
            continue
        record = read_result(output, state, manifest)
        for context in record["contexts"]:
            if "numerical_replay" in context:
                controls.append({"reader": context["reader"], "state_id": state["state_id"],
                                 "context_id": context["context_id"], **context["numerical_replay"]})
            for size, metrics in context["comparisons"].items():
                rows.append({**metrics, "draws": int(size), "reader": context["reader"],
                             "context_id": context["context_id"], "candidate_count": len(context["candidate_ids"]),
                             **{key: state[key] for key in ("task", "episode_id", "state_id")}})
    metrics = ("selected_minus_random_confirmation_gain", "selected_minus_random_prefix_confirmation_gain",
               "pair_order_agreement_decisive", "pair_order_agreement_three_way", "discovery_tied_pair_fraction",
               "confirmation_tied_pair_fraction", "discovery_all_near_tied", "discovery_all_negative",
               "regret_to_confirmation_max_descriptive_only")
    groups = {}
    for reader in ("TREE", "FLAT"):
        for size in (4, 8, 16):
            subset = [row for row in rows if row["reader"] == reader and row["draws"] == size]
            groups[f"{reader}/D{size}"] = {"contexts": len(subset),
                                           "metrics": {key: balanced_mean(subset, key) for key in metrics}}
    summary = {"schema": SCHEMA, "manifest_sha256": manifest["content_sha256"],
               "status": "complete" if complete and not missing else "partial",
               "planned_states": len(manifest["states"]), "completed_states": len(manifest["states"]) - len(missing),
               "missing_state_ids": missing, "workers": receipts, "groups": groups,
               "scope": manifest.get("scope"), "epsilon": EPSILON,
               "aggregation": "contexts within states within episodes within tasks; no population CI claimed",
               "numerical_replay": {
                   "contexts": len(controls),
                   "contexts_exceeding_tolerance": sum(c["exceeds_numerical_tolerance"] for c in controls),
                   "contexts_with_changed_choice": sum(c["exact_max_choice_changed"] for c in controls),
                   "max_abs_gain_difference": max((c["max_abs_gain_difference"] for c in controls), default=None),
                   "controls": controls},
               "limitations": ["FIT states only; noise reliability is not held-out generalization or simulator success.",
                               "Confirmation maxima are descriptive finite-panel ceilings, never achieved oracle performance.",
                               "D4 replays the original four discovery seeds; D8/D16 append 4/12 fresh draws. Fresh16 confirmation never selects.",
                               "Archived-versus-replayed D4 numerical differences are reported separately; primary nested means use replayed D4.",
                               "Near ties, all-negative and singleton contexts remain in denominators; undefined pair metrics report coverage."]}
    atomic_json(output / "summary.json", seal(summary))
    lines = ["# Fixed-context expert-FM packet label reliability", "",
             f"Status: **{summary['status']}**; states {summary['completed_states']}/{summary['planned_states']}.", "",
             "The original four discovery seeds are replayed, then extended to eight and sixteen; a separate fresh bank of sixteen draws measures all choices.",
             "No policy is trained. No simulator is run. Full-H16 discovery selects; first-eight outcomes reuse that selection.", "",
             "| Reader / discovery draws | Contexts | Confirmed gain over random | Executed-prefix gain | Pair agreement (decisive pairs) | All-near-tied contexts |",
             "|---|---:|---:|---:|---:|---:|"]
    def number(value):
        return "undefined" if value is None else f"{value:.6g}"
    for name, group in groups.items():
        m = group["metrics"]
        values = [number(m[key]["mean"]) for key in metrics[:3]]
        lines.append(f"| {name} | {group['contexts']} | {' | '.join(values)} | {number(m['discovery_all_near_tied']['mean'])} |")
    replay = summary["numerical_replay"]
    lines += ["", f"Numerical replay: {replay['contexts_exceeding_tolerance']}/{replay['contexts']} contexts exceed the descriptive 1e-4 gain tolerance; "
              f"maximum absolute archived/replayed gain difference {number(replay['max_abs_gain_difference'])}; "
              f"{replay['contexts_with_changed_choice']} exact-max choices changed.",
              "Task-balanced descriptive means: average contexts within decisions, decisions within episodes, then tasks.",
              "No confidence intervals are claimed for this small, correlated fitting-state panel.", "",
              *[f"- {value}" for value in summary["limitations"]], "",
              "`states/*.json` retain all fresh per-draw losses, original discovery gains, candidate IDs and tie sets.",
              "`summary.json` retains metric-specific inclusion counts and incomplete-worker details."]
    (output / "report.md").write_text("\n".join(lines) + "\n")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--states", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-hours", type=float, default=3.8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args(argv)
    if (min(args.workers, args.states, args.batch_size) < 1 or not 0 <= args.worker_index < args.workers
            or args.seed < 0 or not math.isfinite(args.max_hours) or args.max_hours <= 0):
        parser.error("Require positive finite limits, nonnegative seed and a valid worker index")
    if args.report_only:
        manifest, _, _ = prepare_manifest(args)
        with lock(args.output / "report.lock"):
            result = build_report(args.output, manifest)
    else:
        result = measure(args)
    print(json.dumps({key: result[key] for key in ("status",) if key in result}), flush=True)
    return 0 if result["status"] == "complete" else 75


if __name__ == "__main__":
    raise SystemExit(main())
