"""Matched within-context preference versus gain-regression router fitting.

This is a separately identified adoption of existing completed-packet labels.
The old study is verified by its original runtime before the new source may
consume it. Both objectives see exactly the same candidate pairs. Neither
confirmation labels nor development losses influence fitting or pair sampling.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from stmem.config import source_revision
from stmem.inspection.refinement_data import read_json, stable_seed
from stmem.inspection.utility_router_routes import _validate_parent_receipt, seal_manifest
from stmem.training.checkpoints import file_sha256

SCHEMA = "utility_router_preferences_v1"
OBJECTIVES = ("regression", "preference")
SAMPLER = "uniform_context_uniform_distinct_pair_v1"
PAIR_WEIGHTS = ("equal", "capped_gap")
GAP_WEIGHTING = {
    "reference": "fit_informative_within_context_pairs",
    "quantile": 0.75,
    "min_weight": 0.25,
    "max_weight": 4.0,
    "normalization": "sum_weights_in_batch",
}


def _objective(value):
    if value not in OBJECTIVES:
        raise ValueError("Comparison objective must be regression or preference")
    return value


def _label_inventory(study_path, study):
    from stmem.training.utility_router_data import label_identity, labels_identity

    root = Path(study_path).resolve().parent / "labels"
    bound = labels_identity(root)
    if bound["identity"] != label_identity(study, bound["identity"]["workers"]):
        raise ValueError("Frozen labels differ from their original study identity")
    return {"path": str(root), "identity_sha256": bound["identity_sha256"],
            "dataset_sha256": bound["dataset_sha256"], "states": bound["states"]}


def build_manifest(study_path, study, parent_runtime, source, *, steps=5000, batch=256,
                   seed=None, margin=1e-4, pair_weight="equal"):
    """Bind the exact old study/labels to a fresh objective-comparison identity."""
    study_path = Path(study_path).resolve()
    if read_json(study_path) != study:
        raise ValueError("Prepared study differs from the pinned original study")
    if study["student"]["name"] != "S_STD" or study["student"]["step"] != 95000:
        raise ValueError("Preference comparison requires the frozen S_STD95k student")
    protocol = deepcopy(study["protocol"])
    if (protocol["budget"] != 128 or protocol["execute_targets"] != 8
            or protocol["flow_steps"] != 8 or protocol.get("controller") != "packet"):
        raise ValueError("Preference comparison preserves B128/execute8/flow8 packet control")
    for name, value in (("steps", steps), ("batch", batch)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"Preference fit {name} must be a positive integer")
    if batch < 2 or batch % 2:
        raise ValueError("Matched pair fitting needs an even candidate-row batch of at least two")
    if isinstance(margin, bool) or not math.isfinite(margin) or margin < 0:
        raise ValueError("Pair margin must be a finite nonnegative numerical tolerance")
    if pair_weight not in PAIR_WEIGHTS:
        raise ValueError("Unknown preference pair weighting")
    if seed is None:
        seed = protocol["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("Preference seed must be a nonnegative 32-bit integer")
    protocol["seed"] = seed
    protocol.setdefault("fit", {}).update(steps=steps, batch=batch)
    protocol["preference_comparison"] = {
        "sampler": SAMPLER, "target": "packet", "objectives": list(OBJECTIVES),
        "margin": float(margin), "margin_units": "raw_signed_expert_FM_gain",
        "margin_interpretation": "fixed_numerical_tolerance_not_statistical_certainty",
        "pair_weight": pair_weight, "sampling_uses_labels": False,
        "singleton_contexts": "excluded_from_both_fits_retained_in_full_context_evaluation",
        "uninformative_preference_batch": "zero_connected_loss_skip_optimizer_update",
        "selection_checkpoint": "fixed_final_step_not_confirmation_best",
    }
    if pair_weight == "capped_gap":
        protocol["preference_comparison"]["gap_weighting"] = deepcopy(GAP_WEIGHTING)
    body = {
        "schema": SCHEMA, "source": deepcopy(source),
        "study": {"path": str(study_path), "sha256": file_sha256(study_path),
                  "experiment_id": study["experiment_id"], "source": deepcopy(study["source"])},
        "parent_runtime": deepcopy(parent_runtime), "configuration": deepcopy(study["configuration"]),
        "student": deepcopy(study["student"]), "dependencies": deepcopy(study["dependencies"]),
        "data_identity": deepcopy(study["data_identity"]), "states": deepcopy(study["states"]),
        "protocol": protocol,
        "note": "Fresh matched scorer fits on unchanged labels; no new policy inference or student training.",
    }
    # The receipt must be checked before any old-source adoption is permitted.
    _validate_parent_receipt(body)
    body["labels"] = _label_inventory(study_path, study)
    return seal_manifest(body)


def verify_manifest(path, *, verify_source=True, verify_dependencies=True):
    from stmem.training.utility_router_study import verify_study

    manifest = read_json(path)
    if manifest.get("schema") != SCHEMA or seal_manifest(manifest) != manifest:
        raise ValueError("Preference comparison schema or content hash changed")
    if verify_source and manifest["source"]["source_sha256"] != source_revision()["source_sha256"]:
        raise ValueError("Preference comparison source changed; use its frozen source export")
    _validate_parent_receipt(manifest)
    parent = manifest["study"]
    if file_sha256(parent["path"]) != parent["sha256"]:
        raise ValueError("Original frozen study changed")
    study = verify_study(parent["path"], verify_source=False, verify_dependencies=verify_dependencies)
    if study["experiment_id"] != parent["experiment_id"] or study["source"] != parent["source"]:
        raise ValueError("Adopted study identity differs from the original runtime")
    options = manifest["protocol"]["fit"]
    expected = build_manifest(parent["path"], study, manifest["parent_runtime"], manifest["source"],
                              steps=options["steps"], batch=options["batch"],
                              seed=manifest["protocol"]["seed"],
                              margin=manifest["protocol"]["preference_comparison"]["margin"],
                              pair_weight=manifest["protocol"]["preference_comparison"]["pair_weight"])
    if expected != manifest:
        raise ValueError("Preference labels, state splits or protocol changed")
    return manifest


def objective_study(manifest, objective):
    """A fit is source-owned by the comparison, while labels retain their parent."""
    objective = _objective(objective)
    if (manifest["protocol"]["preference_comparison"].get("pair_weight", "equal") == "capped_gap"
            and objective != "preference"):
        raise ValueError("Capped-gap weighting is a preference-only ablation")
    study = {key: deepcopy(manifest[key]) for key in (
        "experiment_id", "source", "configuration", "student", "dependencies",
        "data_identity", "states", "protocol")}
    study["protocol"]["fit"]["objective"] = objective
    return study


def load_comparison_table(path, reader, objective):
    from stmem.training.utility_router_data import load_label_rows
    from stmem.training.utility_routers import build_table

    manifest = verify_manifest(path)
    original = read_json(manifest["study"]["path"])
    # Validate every row against its ORIGINAL identity before adopting the table.
    table = build_table(load_label_rows(manifest["labels"]["path"], reader), original, reader)
    if table["label_inventory"] != [manifest["labels"]["dataset_sha256"],
                                     manifest["labels"]["identity_sha256"]]:
        raise ValueError("Preference label inventory changed during loading")
    return objective_study(manifest, objective), table


class PairwiseFit:
    """Same label-blind candidate exposure for regression and preference fits."""
    def __init__(self, study, table):
        protocol = study["protocol"]["preference_comparison"]
        if protocol["sampler"] != SAMPLER:
            raise ValueError("Unknown matched pair sampler")
        self.objective = _objective(study["protocol"]["fit"]["objective"])
        self.pair_weight = protocol.get("pair_weight", "equal")
        if self.pair_weight not in PAIR_WEIGHTS:
            raise ValueError("Unknown preference pair weighting")
        if self.pair_weight == "capped_gap":
            if self.objective != "preference":
                raise ValueError("Capped-gap weighting is a preference-only ablation")
            if protocol.get("gap_weighting") != GAP_WEIGHTING:
                raise ValueError("Capped-gap weighting protocol changed")
        self.seed = int(study["protocol"]["seed"])
        self.margin = float(protocol["margin"])
        if not math.isfinite(self.margin) or self.margin < 0:
            raise ValueError("Invalid preference numerical tolerance")
        self.groups = [g for g in table["groups"] if g["partition"] == "fit" and g["count"] >= 2]
        if not self.groups:
            raise ValueError("No fitting context contains two distinct packet candidates")
        self.starts = torch.tensor([g["start"] for g in self.groups])
        self.counts = torch.tensor([g["count"] for g in self.groups])
        gain = table["discovery_packet_gain"]
        pairs, informative, spread, informative_gaps = 0, 0, [], []
        for group in self.groups:
            values = gain[group["start"]:group["start"] + group["count"]]
            left, right = np.triu_indices(len(values), 1)
            pairs += len(left)
            gaps = np.abs(values[left] - values[right])
            informative += int(np.sum(gaps > self.margin))
            spread.append(float(np.ptp(values)))
            if self.pair_weight == "capped_gap":
                if not np.isfinite(values).all() or not np.isfinite(gaps).all():
                    raise ValueError("Gap weighting requires finite fitting discovery gains")
                informative_gaps.append(gaps[gaps > self.margin])
        self.tail_spread_threshold = float(np.quantile(spread, .9))
        self.metadata = {"objective": self.objective, "pair_sampler": SAMPLER,
                         "fit_pair_contexts": len(self.groups), "fit_possible_pairs": pairs,
                         "fit_informative_pairs": informative, "pair_numerical_margin": self.margin,
                         "fit_discovery_spread_p90": self.tail_spread_threshold,
                         "pair_weight": self.pair_weight, "sampling_uses_labels": False}
        self.gap_scale = 1.0
        if self.pair_weight == "capped_gap":
            # Only FIT/discovery labels calibrate the weights. This does not
            # consume RNG, change pair exposure, or inspect confirmation data.
            if informative:
                self.gap_scale = float(np.quantile(np.concatenate(informative_gaps),
                                                  GAP_WEIGHTING["quantile"]))
                if not math.isfinite(self.gap_scale) or self.gap_scale <= 0:
                    raise ValueError("Invalid fitting discovery gap scale")
            self.metadata.update(gap_weighting=deepcopy(GAP_WEIGHTING),
                                 fit_gap_scale=self.gap_scale, fit_gap_scale_pairs=informative,
                                 fit_gap_scale_fallback=not bool(informative))

    def sample(self, batch, step):
        if batch < 2 or batch % 2:
            raise ValueError("Pair batch must contain an even number of candidate rows")
        # A step-addressed private stream is independent of model/evaluation RNG
        # consumption and needs no additional checkpoint state for exact resume.
        generator = torch.Generator().manual_seed(stable_seed(self.seed, SAMPLER, int(step)))
        groups = torch.randint(len(self.groups), (batch // 2,), generator=generator)
        counts = self.counts[groups]
        left = (torch.rand(batch // 2, generator=generator) * counts).long()
        right = (torch.rand(batch // 2, generator=generator) * (counts - 1)).long()
        right += (right >= left).long()
        return (torch.stack((left, right), 1) + self.starts[groups, None]).flatten()

    def loss(self, prediction, gains, scale):
        scores, gains = prediction.reshape(-1, 2), gains.reshape(-1, 2)
        gap = gains[:, 0] - gains[:, 1]
        informative = gap.abs() > self.margin
        count = int(informative.sum().item())
        if self.objective == "regression":
            loss = F.smooth_l1_loss(scores, gains / scale)
        elif count:
            terms = F.softplus(-gap[informative].sign()
                               * (scores[:, 0] - scores[:, 1])[informative])
            if self.pair_weight == "capped_gap":
                weights = (gap[informative].detach().abs() / self.gap_scale).clamp(
                    GAP_WEIGHTING["min_weight"], GAP_WEIGHTING["max_weight"])
                loss = (weights * terms).sum() / weights.sum()
            else:
                loss = terms.mean()
        else:
            loss = prediction.sum() * 0
        metrics = {"training/sampled_pairs": len(gap), "training/informative_pairs": count,
                   "training/informative_pair_fraction": count / len(gap)}
        if self.pair_weight == "capped_gap" and count:
            metrics.update({"training/pair_weight_mean": float(weights.mean().item()),
                            "training/pair_weight_min": float(weights.min().item()),
                            "training/pair_weight_max": float(weights.max().item()),
                            "training/pair_weight_effective_pairs": float(
                                (weights.sum().square() / weights.square().sum()).item())})
        return loss, metrics, self.objective == "regression" or count > 0

    def metrics(self, predictions, table):
        scores = np.asarray(predictions, dtype=np.float64)
        result = {}
        for split, prefix in (("fit", "training"), ("development", "development")):
            values, correct, pairs = [], [], 0
            for group in table["groups"]:
                if group["partition"] != split:
                    continue
                sl = slice(group["start"], group["start"] + group["count"])
                gain, prediction = table["discovery_packet_gain"][sl], scores[sl]
                left, right = np.triu_indices(len(gain), 1)
                gap = gain[left] - gain[right]
                mask = np.abs(gap) > self.margin
                difference = (prediction[left] - prediction[right])[mask]
                signed = np.sign(gap[mask]) * difference
                pairs += int(mask.sum())
                if len(signed):
                    values.append(float(np.logaddexp(0., -signed).mean()))
                    correct.append(float(np.where(signed == 0, .5, signed > 0).mean()))
            result[f"{prefix}/discovery_informative_pairs"] = pairs
            if values:
                result[f"{prefix}/discovery_preference_loss"] = float(np.mean(values))
                result[f"{prefix}/discovery_preference_accuracy"] = float(np.mean(correct))
        return result

    def subgroup_metrics(self, rows, table):
        """Descriptive confirmation outcomes; subgroup definitions use discovery."""
        from stmem.training.utility_routers import choice_summary
        subsets = {"large_discovery_spread": [], "near_tie": [], "all_discovery_nonpositive": []}
        for row in rows:
            gain = table["discovery_packet_gain"][row["start"]:row["start"] + row["count"]]
            spread = float(np.ptp(gain))
            if spread >= self.tail_spread_threshold and spread > self.margin:
                subsets["large_discovery_spread"].append(row)
            if spread <= self.margin:
                subsets["near_tie"].append(row)
            if np.all(gain <= 0):
                subsets["all_discovery_nonpositive"].append(row)
        return {name: choice_summary(items) for name, items in subsets.items()}


def completed_fit(manifest_path, reader, objective, output):
    """Read-only exact fit/evaluation receipt validation for HPC dependencies."""
    from stmem.training.utility_routers import (
        _identity, choice_summary, fit_options, load_utility_router, normalize_reader,
    )

    output = Path(output).resolve()
    reader, objective = normalize_reader(reader), _objective(objective)
    study, table = load_comparison_table(manifest_path, reader, objective)
    expected = _identity(study, table, reader, "packet")
    path = output / "last.pt"
    _, state = load_utility_router(path, device="cpu", expected_reader=reader,
                                  expected_student_sha256=study["student"]["sha256"],
                                  expected_teacher_sha256=study["dependencies"]["teacher_sha256"])
    sha, steps = file_sha256(path), fit_options(study)["steps"]
    complete = read_json(output / "complete.json")
    summary = read_json(output / "evaluation/summary.json")
    choices = read_json(output / "evaluation/choices.json")
    evaluation_identity = read_json(output / "evaluation/identity.json")
    if (state["identity"] != expected or state["step"] != steps
            or complete.get("status") != "complete" or complete.get("completed_steps") != steps
            or complete.get("intended_steps") != steps or complete.get("checkpoint_sha256") != sha
            or complete.get("experiment_id") != study["experiment_id"]
            or complete.get("reader") != reader or complete.get("target") != "packet"
            or summary.get("status") != "complete" or summary.get("router_sha256") != sha
            or summary.get("router_step") != steps or summary.get("experiment_id") != study["experiment_id"]
            or summary.get("reader") != reader or summary.get("objective") != objective
            or summary.get("target") != "packet"
            or summary.get("choices_sha256") != file_sha256(output / "evaluation/choices.json")
            or summary.get("metrics") != choice_summary(choices)
            or evaluation_identity != {"router_sha256": sha, "fit_identity": expected}):
        raise ValueError("Preference fit/evaluation receipt differs from the fixed final checkpoint")
    return {"checkpoint": str(path), "sha256": sha, "step": steps, "reader": reader,
            "target": "packet", "objective": objective, "experiment_id": study["experiment_id"],
            "evaluation": str(output / "evaluation/summary.json"),
            "evaluation_sha256": file_sha256(output / "evaluation/summary.json"),
            "metrics": summary["metrics"]}


def main(argv=None):
    from stmem.training import utility_routers as fitting
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--reader", choices=("TREE", "FLAT"), required=True)
    parser.add_argument("--objective", choices=OBJECTIVES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("train", "evaluate"), default="train")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--max-hours", type=float)
    args = parser.parse_args(argv)
    def loader(path, reader):
        return load_comparison_table(path, reader, args.objective)
    if args.mode == "train":
        if args.checkpoint is not None:
            parser.error("Training resumes its own last.pt; --checkpoint is evaluation-only")
        return fitting.train(args.manifest, args.output, reader=args.reader, target="packet",
                             resume=args.resume, device=args.device, stop_file=args.stop_file,
                             max_hours=args.max_hours, table_loader=loader)
    if args.stop_file is not None or args.max_hours is not None:
        parser.error("Stop options apply only to training")
    fitting.evaluate(args.manifest, args.output, reader=args.reader, target="packet",
                     checkpoint=args.checkpoint, device=args.device, table_loader=loader)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
