#!/usr/bin/env python3
"""Run one random/5k/10k validation panel for an existing specialist checkpoint."""

import argparse
import fcntl
import json
from pathlib import Path
import tempfile

from stmem.tracking import RunTracker
from stmem.training.checkpoints import atomic_checkpoint_link, file_sha256
from stmem.training.periodic_rollouts import PeriodicRollouts, router_rollout_root
from stmem.training.periodic_router_fit import DEFAULT_FIT_LABELS
from stmem.training.runtime import load_checkpoint


def evaluate(checkpoint, output=None, *, fit_labels=None, fit_states=None):
    if fit_states is None and fit_labels is None:
        fit_labels = DEFAULT_FIT_LABELS
    elif fit_states is not None and fit_labels is not None:
        raise ValueError("Choose either --router-fit-labels or --router-fit-states")
    if fit_states is not None and (type(fit_states) is not int or fit_states < 1):
        raise ValueError("router-fit-states must be positive")
    if fit_labels is not None and (type(fit_labels) is not int or fit_labels < 1):
        raise ValueError("router-fit-labels must be positive")
    checkpoint = Path(checkpoint).resolve(strict=True)
    with tempfile.TemporaryDirectory(dir=checkpoint.parent, prefix=".router-eval-") as tmp:
        # Pin the inode before reading the step or weights. last.pt can be replaced during training.
        snapshot = Path(tmp) / "student.pt"
        atomic_checkpoint_link(checkpoint, snapshot)
        sha = file_sha256(snapshot)
        state = load_checkpoint(snapshot)
        cfg, step = state["config"], state["step"]
        if state["stage"] != "compact" or step < 1:
            raise ValueError("Expected a trained compact specialist checkpoint")
        del state
        families = [key for key, weight in cfg["training"]["context_mix"].items() if weight]
        if len(families) != 1 or families[0] not in ("tree", "flat"):
            raise ValueError("The checkpoint must specialize in exactly one TREE or FLAT reader")
        cfg["stage"] = "compact"
        options = cfg["training"].setdefault("periodic_rollouts", {})
        options.update(enabled=True, router_evaluation=True, every_steps=1, gpu_index=0)
        base = Path(output) if output else checkpoint.parent / "checkpoint_evaluations"
        if fit_labels is not None:
            options.pop("router_fit_states", None)
            options["router_fit_labels"] = fit_labels
            suffix = f"_labels{fit_labels}"
        else:
            options.pop("router_fit_labels", None)
            options["router_fit_states"] = fit_states
            suffix = "" if fit_states == 256 else f"_fit{fit_states}"
        directory = base / f"step_{step:08d}_{sha[:16]}{suffix}"
        directory.mkdir(parents=True, exist_ok=True)
        name = f"{cfg.get('tracking', {}).get('name') or families[0]}-router-eval-{step}{suffix}"
        with (directory / "launch.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            receipt = router_rollout_root(directory, fit_labels) / f"step_{step:08d}" / "result.json"
            if not receipt.exists():
                with RunTracker(cfg, directory, job_type="evaluation", name=name,
                                metadata={"student_sha256": sha, "student_step": step},
                                resume=(directory / "tracking.json").exists()) as tracker:
                    manager = PeriodicRollouts(cfg, directory, tracker, family=families[0])
                    try:
                        manager.maybe_start(step, snapshot)
                        if not manager.finish(step):
                            raise InterruptedError(f"Panel interrupted; rerun for checkpoint {sha}")
                        if not receipt.is_file() or json.loads(receipt.read_text()).get("status") != "complete":
                            raise RuntimeError(f"Panel incomplete. See {receipt.parent}")
                    finally:
                        manager.close()
            result = json.loads(receipt.read_text())
            if result.get("status") != "complete":
                raise RuntimeError(f"Previous panel failed. See {receipt}; use a fresh --output to retry")
            return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Parent for the checkpoint-specific validation directory")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--router-fit-labels", type=int, help=f"Candidate labels per fit (default {DEFAULT_FIT_LABELS})")
    budget.add_argument("--router-fit-states", type=int, help="Reproduce a fixed demonstration-state count")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.checkpoint, args.output,
                              fit_states=args.router_fit_states, fit_labels=args.router_fit_labels), indent=2))
