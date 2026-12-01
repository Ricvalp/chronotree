"""CPU audit of learnable contrasts among equal-cost candidates in each context.

All choices use discovery gains. Their effects are measured using independent
confirmation gains, never by maximizing confirmation. All-negative and tied
contexts remain in the denominator. This is a fixed-policy offline diagnostic.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import time

import numpy as np

from stmem.config import digest
from stmem.inspection.refinement_statistics import episode_bootstrap
from stmem.inspection.utility_gain_distribution import SCHEMA as DISTRIBUTION_SCHEMA, _loss_arrays
from stmem.training.checkpoints import atomic_json, file_sha256
from stmem.training.utility_router_data import labels_identity, read_state

SCHEMA = "utility_within_context_audit_v1"
BANKS = ("discovery", "confirmation")
OPERATIONS = ("first", "packet")
SCOPES = ("full", "prefix")


def _progress(phase, **fields):
    print(json.dumps({"event": "utility_context_audit", "phase": phase, **fields}), flush=True)


def _finite(value, name):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite {name}")
    return value


def _validate_context(context, protocol):
    if context["partition"] not in ("fit", "development") or context["reader"] not in ("TREE", "FLAT"):
        raise ValueError("Unknown candidate partition/reader")
    count = len(context["candidate_ids"])
    if not 1 <= count <= protocol["candidate_limit"] or len(set(context["candidate_ids"])) != count:
        raise ValueError("Invalid or repeated candidate IDs")
    cost = context["packet_cost"]
    if isinstance(cost, bool) or not isinstance(cost, int) or not 1 <= cost <= protocol["packet_max_cost"]:
        raise ValueError("Invalid positive packet token cost")
    for scope in SCOPES:
        for operation in OPERATIONS:
            for bank in BANKS:
                field = f"{scope}_{operation}_{bank}"
                values = np.asarray(context[field], dtype=np.float64)
                if values.shape != (count,) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid candidate gains: {field}")
                context[field] = values
    return context


def from_labels(root):
    root = Path(root).resolve()
    def progress(done, total):
        if done % 128 == 0 or done == total:
            _progress("validating_labels", states=done, total=total)
    bound = labels_identity(root, progress=progress)
    identity = bound["identity"]
    contexts, exclusions = [], defaultdict(int)
    for number, state in enumerate(identity["states"]):
        metadata, arrays = read_state(root, state, identity)
        committed = bound["states"][state["state_id"]]
        if (metadata["npz_sha256"] != committed["npz_sha256"] or
                file_sha256(root / "states" / f"{state['state_id']}.json") != committed["json_sha256"]):
            raise ValueError("Labels changed after complete inventory validation")
        for exclusion in metadata["exclusions"]:
            exclusions[f"{state['partition']}/{exclusion['reader']}/{exclusion['reason']}"] += 1
        for panel in metadata["contexts"]:
            if any(candidate["cost"] != panel["packet_cost"] for candidate in panel["candidates"]):
                raise ValueError("Candidates in one context have unequal token cost")
            values = _loss_arrays(panel, arrays, metadata)
            context = {key: state[key] for key in ("partition", "task", "episode_id", "state_id", "decision_index")}
            context.update({key: panel[key] for key in ("reader", "context_id", "packet_cost", "prefix_stratum")})
            context["background_tokens"] = panel["background_count"]
            context["candidate_ids"] = [str(candidate["candidate_id"]) for candidate in panel["candidates"]]
            context.update({f"{s}_{o}_{b}": values[f"{s}_{o}_{b}"] for s in SCOPES for o in OPERATIONS for b in BANKS})
            contexts.append(_validate_context(context, identity["protocol"]))
        if number % 128 == 0 or number + 1 == len(identity["states"]):
            _progress("reading_labels", states=number+1, total=len(identity["states"]))
    source = {"kind": "complete_expert_fm_labels", "path": str(root),
        "dataset_sha256": bound["dataset_sha256"], "label_identity_sha256": bound["identity_sha256"],
        "study_id": identity["study_id"], "student_sha256": identity["student_sha256"],
        "student_step": identity["student_step"], "protocol": identity["protocol"],
        "source_of_labels": identity["source"], "planned_states": len(identity["states"]),
        "exclusions": dict(exclusions), "raw_draw_validation": True}
    return contexts, source


def from_distribution_report(root):
    """Use already validated scalar labels without checkpoints or HPC paths."""
    root = Path(root).resolve()
    receipt_path = root / "complete.json"
    receipt = json.loads(receipt_path.read_text())
    expected = {"summary.json", "report.md", "index.html", "candidates.csv.gz"}
    if (receipt.get("schema") != DISTRIBUTION_SCHEMA or receipt.get("status") != "complete"
            or set(receipt.get("artifacts", {})) != expected):
        raise ValueError("Expected a completed gain-distribution report")
    for name, sha in receipt["artifacts"].items():
        if file_sha256(root / name) != sha:
            raise ValueError(f"Distribution artifact checksum differs: {name}")
    summary = json.loads((root / "summary.json").read_text())
    if (summary.get("schema") != DISTRIBUTION_SCHEMA or summary.get("status") != "complete"
            or digest(summary) != receipt.get("summary_digest")
            or summary["dataset_sha256"] != receipt.get("dataset_sha256")
            or summary["candidate_csv_sha256"] != receipt["artifacts"]["candidates.csv.gz"]):
        raise ValueError("Distribution summary identity differs from its receipt")
    grouped = {}
    fixed = ("partition", "reader", "task", "episode_id", "state_id", "decision_index",
             "context_id", "packet_cost", "background_tokens", "prefix_stratum")
    gains = tuple(f"{s}_{o}_{b}" for s in SCOPES for o in OPERATIONS for b in BANKS)
    with gzip.open(root / "candidates.csv.gz", "rt", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set((*fixed, "candidate_id", *gains)) <= set(reader.fieldnames or []):
            raise ValueError("Distribution CSV lacks required raw gain/identity columns")
        for number, row in enumerate(reader):
            common = {key: row[key] for key in fixed}
            for name in ("decision_index", "packet_cost", "background_tokens", "prefix_stratum"):
                common[name] = int(common[name])
            key = (common["partition"], common["reader"], common["state_id"], common["context_id"])
            context = grouped.setdefault(key, {**common, "candidate_ids": [], **{name: [] for name in gains}})
            if any(context[name] != common[name] for name in fixed):
                raise ValueError("Candidates disagree on context identity or token cost")
            context["candidate_ids"].append(str(row["candidate_id"]))
            for name in gains:
                context[name].append(_finite(row[name], name))
            if number and number % 16384 == 0:
                _progress("reading_candidate_csv", candidates=number)
    contexts = [_validate_context(context, summary["protocol"]) for context in grouped.values()]
    if file_sha256(root / "candidates.csv.gz") != receipt["artifacts"]["candidates.csv.gz"]:
        raise ValueError("Candidate CSV changed during the audit")
    # Assert export completeness, not merely checksum integrity.
    for partition in ("fit", "development"):
        for reader in ("TREE", "FLAT"):
            selected = [c for c in contexts if c["partition"] == partition and c["reader"] == reader]
            view = summary["views"].get(f"{partition}/{reader}/full/first/total")
            if view is None:
                if selected:
                    raise ValueError("Candidate CSV has an undeclared group")
                continue
            counts = view["counts"]
            observed = {"contexts": len(selected), "candidates": sum(len(c["candidate_ids"]) for c in selected),
                "states": len({c["state_id"] for c in selected}),
                "episodes": len({(c["task"], c["episode_id"]) for c in selected}),
                "tasks": len({c["task"] for c in selected})}
            if observed != counts:
                raise ValueError("Candidate CSV coverage differs from its distribution summary")
    source = {"kind": "verified_distribution_report", "path": str(root),
        "receipt_sha256": file_sha256(receipt_path), "artifacts": receipt["artifacts"],
        **{key: summary[key] for key in ("dataset_sha256", "study_id", "student_sha256", "student_step",
            "protocol", "source_of_labels", "planned_states", "exclusions")},
        "raw_draw_validation": False,
        "noise_note": "Uses the verified export's independent-bank means; no per-draw uncertainty is recomputed"}
    return contexts, source


def _choice(discovery, confirmation, epsilon):
    chosen = np.flatnonzero(discovery >= discovery.max()-epsilon)
    low = np.flatnonzero(discovery <= discovery.min()+epsilon)
    return {"chosen": chosen, "low": low,
            "selected_discovery_gain": float(discovery[chosen].mean()),
            "selected_confirmation_gain": float(confirmation[chosen].mean()),
            "random_confirmation_gain": float(confirmation.mean()),
            "selected_minus_random_confirmation_gain": float(confirmation[chosen].mean()-confirmation.mean()),
            "selected_minus_low_confirmation_gain": float(confirmation[chosen].mean()-confirmation[low].mean()),
            "discovery_tie_count": len(chosen), "discovery_tie_fraction": len(chosen)/len(discovery)}


def contrast(discovery, confirmation, *, epsilon):
    """Within-context diversity, then honest out-of-bank selection utility."""
    d, c = np.asarray(discovery, dtype=np.float64), np.asarray(confirmation, dtype=np.float64)
    if d.ndim != 1 or len(d) < 1 or c.shape != d.shape or not np.isfinite(d).all() or not np.isfinite(c).all():
        raise ValueError("Candidate comparisons require paired finite gain vectors")
    choice = _choice(d, c, epsilon)
    row = {key: value for key, value in choice.items() if key not in ("chosen", "low")}
    for bank, values in zip(BANKS, (d, c)):
        row.update({f"{bank}_mean_gain": float(values.mean()), f"{bank}_range": float(np.ptp(values)),
                    f"{bank}_std": float(values.std()),
                    f"{bank}_all_near_tied": int(np.ptp(values) <= epsilon),
                    f"{bank}_all_negative": int(np.all(values < -epsilon)),
                    f"{bank}_no_positive": int(np.all(values <= epsilon))})
    left, right = np.triu_indices(len(d), 1)
    delta_d, delta_c = d[left]-d[right], c[left]-c[right]
    informative = np.abs(delta_d) > epsilon
    signed_confirmed = np.sign(delta_d[informative])*delta_c[informative]
    row.update({"candidate_count": len(d), "candidate_pair_count": len(left),
                "discovery_non_tied_pairs": int(informative.sum()),
                "discovery_non_tied_pair_fraction": float(informative.mean()) if len(informative) else 0.,
                "pair_preference_confirmed_fraction": float(np.mean(signed_confirmed > epsilon)) if len(signed_confirmed) else None,
                "pair_preference_reversed_fraction": float(np.mean(signed_confirmed < -epsilon)) if len(signed_confirmed) else None,
                "pair_preference_confirmation_tied_fraction": float(np.mean(np.abs(signed_confirmed) <= epsilon)) if len(signed_confirmed) else None,
                "pair_discovery_direction_confirmation_margin": float(signed_confirmed.mean()) if len(signed_confirmed) else None})
    return row


def audit_context(context, epsilon):
    common = {key: context[key] for key in ("partition", "reader", "task", "episode_id", "state_id",
        "decision_index", "context_id", "packet_cost", "background_tokens", "prefix_stratum")}
    rows = []
    for scope in SCOPES:
        for operation in OPERATIONS:
            d, c = (context[f"{scope}_{operation}_{bank}"] for bank in BANKS)
            result = contrast(d, c, epsilon=epsilon)
            choice = _choice(d, c, epsilon)
            cost = 1 if operation == "first" else context["packet_cost"]
            row = {**common, "scope": scope, "operation": operation, "delta_tokens": cost,
                **result, "selected_candidate_ids": [context["candidate_ids"][i] for i in choice["chosen"]],
                "selected_minus_random_confirmation_gain_per_token": result["selected_minus_random_confirmation_gain"] / cost}
            # The deployed immediate/packet scorers both execute the completed
            # packet. These matched contrasts always choose on FULL discovery.
            if scope == "full":
                for evaluated_scope in SCOPES:
                    final = context[f"{evaluated_scope}_packet_confirmation"]
                    row[f"choice_packet_{evaluated_scope}_confirmation_gain"] = float(final[choice["chosen"]].mean())
                    row[f"choice_packet_{evaluated_scope}_minus_random"] = float(final[choice["chosen"]].mean()-final.mean())
                row["choice_packet_cost"] = context["packet_cost"]
            rows.append(row)
    return rows


def _validate_collection(contexts):
    seen, partitions, states = set(), {}, {}
    for context in contexts:
        key = (context["reader"], context["state_id"], context["context_id"])
        if key in seen:
            raise ValueError("Repeated context identity")
        seen.add(key)
        episode = (context["task"], context["episode_id"])
        if episode in partitions and partitions[episode] != context["partition"]:
            raise ValueError("Episode leakage between fitting and development")
        partitions[episode] = context["partition"]
        identity = (context["task"], context["episode_id"], context["decision_index"], context["partition"])
        if context["state_id"] in states and states[context["state_id"]] != identity:
            raise ValueError("Decision state identity changed between contexts")
        states[context["state_id"]] = identity


def variance_decomposition(contexts, scope, operation, bank):
    """Exact candidate-weighted total = within-context + between-context variance."""
    values = [context[f"{scope}_{operation}_{bank}"] for context in contexts]
    n = sum(map(len, values))
    if not n:
        return {"candidate_count": 0, "total_variance": None, "within_context_variance": None,
                "between_context_mean_variance": None, "within_fraction": None}
    mean = sum(float(value.sum()) for value in values)/n
    within = sum(float(np.square(value-value.mean()).sum()) for value in values)/n
    between = sum(len(value)*(float(value.mean())-mean)**2 for value in values)/n
    return {"candidate_count": n, "mean_gain": mean, "total_variance": within+between,
            "within_context_variance": within, "between_context_mean_variance": between,
            "within_fraction": within/(within+between) if within+between else None}


def summarize(contexts, *, epsilon, bootstrap_draws):
    _validate_collection(contexts)
    rows = [row for context in contexts for row in audit_context(context, epsilon)]
    grouped = defaultdict(list)
    for row in rows:
        grouped[f"{row['partition']}/{row['reader']}/{row['scope']}/{row['operation']}"].append(row)
    summaries = {}
    for key, group in sorted(grouped.items()):
        _progress("summarizing", group=key, contexts=len(group))
        partition, reader, scope, operation = key.split("/")
        matched = [c for c in contexts if c["partition"] == partition and c["reader"] == reader]
        scalar_fields = [name for name, value in group[0].items() if isinstance(value, (int, float)) and name not in
            ("decision_index", "packet_cost", "background_tokens", "prefix_stratum", "delta_tokens", "choice_packet_cost")]
        fields = {name: episode_bootstrap(group, name, draws=bootstrap_draws, seed=2701) for name in scalar_fields}
        # Optional pair metrics can be None in the first context. Include their
        # denominators explicitly instead of silently dropping tied contexts.
        for name in ("pair_preference_confirmed_fraction", "pair_preference_reversed_fraction",
                     "pair_preference_confirmation_tied_fraction", "pair_discovery_direction_confirmation_margin"):
            fields[name] = episode_bootstrap(group, name, draws=bootstrap_draws, seed=2701)
        for name in fields:
            fields[name]["included_contexts"] = sum(row.get(name) is not None for row in group)
            fields[name]["total_contexts"] = len(group)
        summaries[key] = {"counts": {"contexts": len(group),
            "candidates": sum(row["candidate_count"] for row in group),
            "states": len({row["state_id"] for row in group}),
            "episodes": len({(row["task"], row["episode_id"]) for row in group}),
            "tasks": len({row["task"] for row in group})},
            "metrics": fields,
            "variance_decomposition": {bank: variance_decomposition(matched, scope, operation, bank) for bank in BANKS},
            "per_task": {task: {name: episode_bootstrap([r for r in group if r["task"] == task], name,
                                                       draws=bootstrap_draws, seed=2701)
                                for name in ("selected_minus_random_confirmation_gain", "discovery_range",
                                             "discovery_all_near_tied", "discovery_all_negative")}
                         for task in sorted({row["task"] for row in group})}}
    return rows, summaries


def _report(summary):
    lines = ["# Within-context candidate contrast audit", "",
        f"Study `{summary['source']['study_id']}`; frozen student step {summary['source']['student_step']}.", "",
        "Every eligible context is retained, including all-negative, tied and single-candidate contexts. All candidate comparisons have equal token cost within their context.", "",
        f"Numerical near-tie/zero threshold: `{summary['epsilon']}` in raw expert-FM gain units. Selection averages uniformly over the discovery near-best tie set.", "",
        "Positive selected-minus-random means the choice made using discovery losses improves independently measured confirmation gain over a uniformly random candidate. This is loss-informed diagnostic selection, not a deployed router or confirmation oracle.", "",
        "| Partition / reader / horizon / refinement | Contexts | Discovery all near-tied | Discovery all negative | Selected − random confirmation gain [95% episode interval] | Within-context share of candidate variance (confirmation) |",
        "|---|---:|---:|---:|---:|---:|"]
    def percent(value):
        return "undefined" if value is None else f"{100*value:.2f}%"
    def estimate(value):
        if value["mean"] is None:
            return "undefined"
        text = f"{value['mean']:.6g}"
        return text + (f" [{value['interval'][0]:.6g}, {value['interval'][1]:.6g}]" if value["interval"] else " [insufficient episodes]")
    for key, group in summary["groups"].items():
        m = group["metrics"]
        lines.append(f"| {key} | {group['counts']['contexts']} | {percent(m['discovery_all_near_tied']['mean'])} | "
            f"{percent(m['discovery_all_negative']['mean'])} | {estimate(m['selected_minus_random_confirmation_gain'])} | "
            f"{percent(group['variance_decomposition']['confirmation']['within_fraction'])} |")
    lines += ["", "## Matched completed-packet outcomes", "",
        "Both credit rules here select from full-chunk discovery gains; first-move credit and packet credit are each evaluated after the whole packet on fresh confirmation. Prefix outcomes do not reselect candidates using prefix losses.", "",
        "| Partition / reader / credit | Completed-packet full gain over random | Completed-packet executed-prefix gain over random |",
        "|---|---:|---:|"]
    for key, group in summary["groups"].items():
        if "/full/" not in key:
            continue
        m = group["metrics"]
        lines.append(f"| {key.replace('/full/', '/')} | {estimate(m['choice_packet_full_minus_random'])} | {estimate(m['choice_packet_prefix_minus_random'])} |")
    lines += ["", "Summary statistics average contexts within decisions, decisions within episodes, and episodes within tasks. Bootstrap resamples episodes within tasks; one training seed is represented. Individual candidate pairs and noise draws are not independent trials. A singleton episode in any included task suppresses the interval.",
        "", "Variance decomposition is separately candidate-weighted: total marginal variance = variance within contexts + variance between context means. A large marginal tail can be common to all candidates in a context and therefore unhelpful for choosing among them.",
        "", "Prefix-only rows in the first table are descriptive hypothetical prefix-objective choices; actual pilot targets use full-chunk losses. The matched packet table always keeps that full-chunk selection rule.",
        "", "No maximum over confirmation gains is presented as achieved gain or oracle regret. Pair-ranking agreement is conditional on non-tied discovery pairs, with included/total context denominators retained in summary.json. The selected-minus-random result always includes ties and all-negative contexts.",
        "", "Outputs: contexts.csv, summary.json and complete.json. No policy inference, fitting, selection changes, or simulator trials were run."]
    return "\n".join(lines) + "\n"


def run(output, *, labels=None, distribution_report=None, epsilon=1e-4, bootstrap_draws=2000):
    if (labels is None) == (distribution_report is None):
        raise ValueError("Choose exactly one label dataset or distribution report")
    if not math.isfinite(epsilon) or epsilon < 0 or not 1 <= bootstrap_draws <= 10000:
        raise ValueError("Use a finite nonnegative epsilon and 1–10000 bootstrap draws")
    source_root = Path(labels if labels is not None else distribution_report).resolve()
    output = Path(output).resolve()
    if output == source_root or source_root in output.parents:
        raise ValueError("Write the audit outside the immutable input directory")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Choose a fresh audit output directory")
    started = time.perf_counter()
    _progress("validating_input", source=str(source_root))
    contexts, source = from_labels(source_root) if labels is not None else from_distribution_report(source_root)
    _progress("auditing_contexts", contexts=len(contexts))
    rows, groups = summarize(contexts, epsilon=epsilon, bootstrap_draws=bootstrap_draws)
    summary = {"schema": SCHEMA, "status": "complete", "source": source, "epsilon": epsilon,
        "bootstrap_draws": bootstrap_draws, "bootstrap_seed": 2701,
        "selection_rule": "uniform average over discovery gains within epsilon of the maximum",
        "control": "uniform random candidate expectation within the same equal-cost context",
        "scope": "paired-bank offline diagnostic; no learned-router, oracle or closed-loop success claim",
        "groups": groups, "contexts": len(contexts), "analysis_source_sha256": file_sha256(Path(__file__)),
        "elapsed_seconds": time.perf_counter()-started}
    output.mkdir(parents=True, exist_ok=True)
    fields = sorted({name for row in rows for name in row})
    with (output / "contexts.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: json.dumps(value) if isinstance(value, list) else value for key, value in row.items()} for row in rows)
    atomic_json(summary, output / "summary.json")
    (output / "report.md").write_text(_report(summary))
    atomic_json({"schema": SCHEMA, "status": "complete", "dataset_sha256": source["dataset_sha256"],
        "summary_digest": digest(summary), "artifacts": {name: file_sha256(output / name)
            for name in ("contexts.csv", "summary.json", "report.md")}}, output / "complete.json")
    return {"status": "complete", "output": str(output), "contexts": len(contexts), "groups": len(groups),
            "elapsed_seconds": time.perf_counter()-started}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--labels", type=Path)
    inputs.add_argument("--distribution-report", type=Path, help="Verified copied gain-distribution report; no raw labels required")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epsilon", type=float, default=1e-4)
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    args = parser.parse_args(argv)
    result = run(args.output, labels=args.labels, distribution_report=args.distribution_report,
                 epsilon=args.epsilon, bootstrap_draws=args.bootstrap_draws)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
