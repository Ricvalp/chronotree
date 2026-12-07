"""Fit and evaluate both router endpoints on immutable numbered student snapshots."""

import argparse
from copy import deepcopy
import fcntl
import json
from math import ceil, isfinite
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from stmem.config import source_revision
from stmem.evaluation.protocol import inference_contract
from stmem.evaluation.workload import planned_episodes
from stmem.tracking import RunTracker
from stmem.training.checkpoints import atomic_checkpoint_link, atomic_json, file_sha256
from stmem.training.periodic_router_fit import DEFAULT_FIT_LABELS, ENDPOINTS, fit_protocol
from stmem.training.runtime import load_checkpoint


NUMBERED = re.compile(r"step_(\d{8})\.pt")
RANDOM = "random_packet"


def read(path):
    return json.loads(path.read_text())


def bind(path, identity):
    if path.exists():
        if read(path) != identity:
            raise ValueError(f"Different experiment inputs for {path}; use a separate --output")
    else:
        atomic_json(identity, path)


def checkpoint_config(path, step, episodes):
    state = load_checkpoint(path)
    if state["stage"] != "compact" or state["step"] != step or step <= 0:
        raise ValueError(f"Expected a compact checkpoint saved at step {step}: {path}")
    cfg = deepcopy(state["config"])
    if cfg["data"].get("synthetic"):
        raise ValueError("Student router validation requires a real specialist student")
    cfg["stage"] = "compact"
    options = cfg["training"].setdefault("periodic_rollouts", {})
    options.pop("router_fit_states", None)
    options["router_fit_labels"] = DEFAULT_FIT_LABELS
    cfg["evaluation"].pop("utility_routing", None)
    cfg["evaluation"].update(
        split="val",
        video_cap=0,
        validation_episode_total=episodes,
        episode_count=ceil(episodes / len(cfg["data"]["tasks"])),
    )
    return cfg


def scientific_panel(cfg, protocol):
    contract = inference_contract(cfg)
    contract["model"] = dict(contract["model"], execute=protocol["execute_targets"])
    contract["evaluation"].pop("utility_routing", None)
    return contract


def inspect_outcome(output, cfg, step, student_sha, variant, source_sha, router_sha=None):
    """Use exactly the same manifest checks for fresh, resumed and imported results."""
    marker = read(output / "complete.json")
    manifest_path = output / "manifest.json"
    manifest = read(manifest_path)
    summary = read(output / "summary.json")
    overall = summary["overall"]
    protocol = fit_protocol(cfg)
    expected_roster = [list(key) for key in planned_episodes(cfg)]
    episodes = len(expected_roster)
    settings = manifest["config"]["evaluation"]["utility_routing"]
    selection = "random" if variant == RANDOM else "learned"
    required_hashes = [student_sha] if router_sha is None else [student_sha, router_sha]
    if (
        marker["status"] != "complete"
        or marker["manifest_sha256"] != file_sha256(manifest_path)
        or summary["status"] != "complete"
        or not overall["complete"]
        or overall["errors"]
        or overall["planned"] != episodes
        or overall["recorded"] != episodes
        or manifest["source"]["source_sha256"] != source_sha
        or manifest["policy_checkpoint_sha256"] != student_sha
        or manifest["policy_checkpoint_step"] != step
        or sorted(manifest["checkpoints"].values()) != sorted(required_hashes)
        or manifest["method"] != protocol["reader"]
        or manifest["budget"] != protocol["budget"]
        or manifest["split"] != "val"
        or manifest["planned"] != expected_roster
        or manifest.get("selection_family") is not None
        or manifest.get("intervention") != "none"
        or manifest["config"]["seed"] != cfg["seed"]
        or manifest["config"]["model"]["execute"] != protocol["execute_targets"]
        or scientific_panel(manifest["config"], protocol) != scientific_panel(cfg, protocol)
        or settings["controller"] != "packet"
        or settings["selection"] != selection
        or any(
            settings["protocol"][key] != protocol[key]
            for key in (
                "reader",
                "budget",
                "candidate_limit",
                "packet_max_cost",
                "execute_targets",
                "flow_steps",
            )
        )
    ):
        raise ValueError(f"Incomplete, errored or mismatched {variant} evaluation: {output}")
    if router_sha and settings["protocol"] != protocol:
        raise ValueError(f"Router fitting protocol differs for {output}")
    macro = summary["macro_success"]
    if (
        not isfinite(macro)
        or not 0 <= macro <= 1
        or overall["success_rate"] != overall["successes"] / episodes
    ):
        raise ValueError(f"Invalid success rates in {output}")
    return dict(
        step=step,
        checkpoint_sha256=student_sha,
        variant=variant,
        episodes=episodes,
        successes=overall["successes"],
        success_rate=overall["success_rate"],
        macro_success=macro,
        timeouts=overall["timeouts"],
        router_sha256=router_sha,
        evaluation=str(output),
        manifest_sha256=marker["manifest_sha256"],
    )


def check_stop():
    stop = os.environ.get("STMEM_STOP_FILE")
    if stop and Path(stop).exists():
        raise InterruptedError("The allocation requested a stop. Rerun the sweep to continue.")


def run_module(module, args, log):
    check_stop()
    print(f"Starting {module} (log: {log})", flush=True)
    # The sweep coordinator exclusively owns telemetry. Keep all allocated GPUs visible.
    env = dict(
        os.environ,
        WANDB_MODE="disabled",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    # load_config applies site environment overrides. Use the locations pinned in this student's config.
    for key in ("STMEM_DATA_ROOT", "STMEM_CACHE_ROOT", "STMEM_RUN_ROOT"):
        env.pop(key, None)
    with log.open("ab") as stream:
        subprocess.run(
            [sys.executable, "-u", "-m", module, *map(str, args)],
            stdout=stream,
            stderr=subprocess.STDOUT,
            env=env,
            check=True,
        )


def fit_endpoints(panel, snapshot, cfg, student_sha, step, source_sha):
    directory = panel / "routers"
    receipt = directory / "fit.json"
    if not receipt.exists():
        run_module(
            "stmem.training.periodic_router_fit",
            ["--config", panel / "config.json", "--checkpoint", snapshot, "--output", directory],
            panel / "fit.log",
        )
    fitted = read(receipt)
    if (
        fitted["status"] != "complete"
        or fitted["student_sha256"] != student_sha
        or fitted["identity"]["student_sha256"] != student_sha
        or fitted["identity"]["student_step"] != step
        or fitted["identity"]["source_sha256"] != source_sha
        or fitted["identity"]["protocol"] != fit_protocol(cfg)
        or fitted["labels"]["candidate_labels"] != DEFAULT_FIT_LABELS
    ):
        raise ValueError(f"Router fit differs from checkpoint or label protocol: {directory}")
    return fitted["router_sha256"]


def rollout(
    panel, snapshot, cfg, step, sha, variant, gpus, workers, source_sha, router=None, router_sha=None
):
    directory = panel / variant
    # The simulator records infrastructure errors durably. A restart of that directory would
    # keep returning the old errors. Preserve the failed attempt and rerun the identical roster.
    summary_path = directory / "summary.json"
    if summary_path.is_file() and read(summary_path)["overall"]["errors"]:
        archived = Path(tempfile.mkdtemp(prefix=variant + "_failed_", dir=panel)) / variant
        directory.rename(archived)
        print(f"Retrying {variant}; previous infrastructure errors preserved in {archived}", flush=True)
    if not (directory / "complete.json").exists():
        protocol = fit_protocol(cfg)
        selection = (
            ["--packet-selection", "random"]
            if router is None
            else ["--packet-selection", "learned", "--router-checkpoint", router]
        )
        if router is not None and file_sha256(router) != router_sha:
            raise ValueError(f"Router checksum differs from its fit receipt: {router}")
        run_module(
            "stmem.evaluation.parallel",
            [
                "--config",
                panel / "config.json",
                "--checkpoint",
                snapshot,
                *selection,
                "--output",
                directory,
                "--split",
                "val",
                "--method",
                protocol["reader"],
                "--episode-count",
                cfg["evaluation"]["episode_count"],
                "--video-cap",
                0,
                "--num-gpus",
                gpus,
                "--workers-per-gpu",
                workers,
                "--threads-per-worker",
                1,
                "--execute-actions",
                protocol["execute_targets"],
                "--budget",
                protocol["budget"],
                "--resume",
            ],
            panel / f"{variant}.log",
        )
    return inspect_outcome(directory, cfg, step, sha, variant, source_sha, router_sha)


def promote(root, panel, snapshot, router, outcome):
    name = "best_" + outcome["variant"]
    receipt = root / (name + ".json")
    previous = read(receipt) if receipt.exists() else None
    if previous and previous["macro_success"] >= outcome["macro_success"]:
        return previous
    if file_sha256(router) != outcome["router_sha256"]:
        raise ValueError(f"Cannot promote a different router: {router}")
    # Both files are immutable before the authoritative receipt changes. A crash leaves the previous pair valid.
    pair = panel / name
    atomic_checkpoint_link(snapshot, pair / "student.pt")
    atomic_checkpoint_link(router, pair / "router.pt")
    best = dict(
        outcome,
        student_path=str((pair / "student.pt").relative_to(root)),
        router_path=str((pair / "router.pt").relative_to(root)),
    )
    atomic_json(best, receipt)
    if previous:
        for field in ("student_path", "router_path"):
            (root / previous[field]).unlink(missing_ok=True)
    return best


def random_outcome(run_dir, panel, snapshot, cfg, step, sha, include_random, gpus, workers, source_sha):
    saved = panel / f"{RANDOM}_result.json"
    if saved.is_file():
        previous = read(saved)
        outcome = inspect_outcome(Path(previous["evaluation"]), cfg, step, sha, RANDOM, source_sha)
        if outcome["manifest_sha256"] != previous["manifest_sha256"]:
            raise ValueError(f"Random rollout changed after publishing: {saved}")
        return outcome
    online = run_dir / "rollouts/random_packet" / panel.name
    if (online / "result.json").is_file() and read(online / "result.json").get("status") == "complete":
        try:
            return inspect_outcome(online / "evaluation", cfg, step, sha, RANDOM, source_sha)
        except (ValueError, KeyError, OSError) as exc:
            print(f"Ignoring incompatible training random result at {online}: {exc}", flush=True)
    if include_random or (panel / RANDOM / "complete.json").exists():
        return rollout(panel, snapshot, cfg, step, sha, RANDOM, gpus, workers, source_sha)
    return None


def publish(panel, outcome, tracker):
    variant = outcome["variant"]
    path = panel / f"{variant}_result.json"
    published = read(path).get("logged_run_id") if path.exists() else None
    run_id = tracker.identity.get("id")
    if tracker.enabled and published != run_id:
        metrics = {
            f"rollout/{variant}_{key}": outcome[key]
            for key in ("success_rate", "macro_success", "episodes", "timeouts")
        }
        tracker.log({"rollout/checkpoint_step": outcome["step"], **metrics}, step=outcome["step"])
        published = run_id
    atomic_json(dict(outcome, logged_run_id=published), path)


def sweep(run_dir, *, output=None, include_random=False, num_gpus=4, workers_per_gpu=4, episodes=200):
    run_dir = Path(run_dir).resolve(strict=True)
    checkpoints = sorted(
        (int(m[1]), p) for p in run_dir.glob("step_*.pt") if (m := NUMBERED.fullmatch(p.name))
    )
    if not checkpoints:
        raise ValueError(f"No numbered student checkpoints in {run_dir}; wait for the first 10k snapshot")
    if min(num_gpus, workers_per_gpu, episodes) < 1:
        raise ValueError("GPU, worker and episode counts must be positive")
    root = Path(output).resolve() if output else run_dir / "router_sweep"
    root.mkdir(exist_ok=True, parents=True)
    with (root / "sweep.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        source_sha = source_revision()["source_sha256"]
        first_step, first = checkpoints[0]
        first_cfg = checkpoint_config(first, first_step, episodes)

        def identity(cfg):
            protocol = fit_protocol(cfg)
            return {
                "schema": "student_router_sweep_v1",
                "source_sha256": source_sha,
                "run_dir": str(run_dir),
                "fit_protocol": protocol,
                "inference": scientific_panel(cfg, protocol),
                "planned": [list(pair) for pair in planned_episodes(cfg)],
            }

        intended = identity(first_cfg)
        bind(root / "protocol.json", intended)
        name = f"{first_cfg['tracking'].get('name') or run_dir.parent.parent.name}-router-sweep"
        cfg_tracking = deepcopy(first_cfg)
        cfg_tracking["tracking"]["enabled"] = True
        with RunTracker(
            cfg_tracking,
            root,
            name=name,
            job_type="evaluation",
            metadata={"study": intended},
            resume=(root / "tracking.json").exists(),
        ) as tracker:
            for step, checkpoint in checkpoints:
                check_stop()
                cfg = first_cfg if checkpoint == first else checkpoint_config(checkpoint, step, episodes)
                bind(root / "protocol.json", identity(cfg))
                panel = root / checkpoint.stem
                snapshot = panel / "student.pt"
                # Numbered checkpoints are atomically saved and immutable. Pin the inode, including across allocations.
                if not snapshot.exists():
                    atomic_checkpoint_link(checkpoint, snapshot)
                sha = file_sha256(snapshot)
                if not snapshot.samefile(checkpoint) and sha != file_sha256(checkpoint):
                    raise ValueError(f"Different numbered checkpoint for existing step {step}")
                bind(panel / "checkpoint.json", {"step": step, "sha256": sha})
                cfg = deepcopy(cfg)
                cfg["tracking"]["enabled"] = False
                bind(panel / "config.json", cfg)
                print(f"Student step {step}, checkpoint {sha[:16]}", flush=True)
                result = random_outcome(
                    run_dir,
                    panel,
                    snapshot,
                    cfg,
                    step,
                    sha,
                    include_random,
                    num_gpus,
                    workers_per_gpu,
                    source_sha,
                )
                if result is not None:
                    publish(panel, result, tracker)
                hashes = fit_endpoints(panel, snapshot, cfg, sha, step, source_sha)
                for updates in ENDPOINTS:
                    variant = f"router_{updates // 1000}k"
                    router = panel / "routers" / f"step_{updates:08d}.pt"
                    result = rollout(
                        panel,
                        snapshot,
                        cfg,
                        step,
                        sha,
                        variant,
                        num_gpus,
                        workers_per_gpu,
                        source_sha,
                        router,
                        hashes[str(updates)],
                    )
                    best = promote(root, panel, snapshot, router, result)
                    publish(panel, result, tracker)
                    tracker.summary(
                        {
                            f"rollout/{variant}_best_macro_success": best["macro_success"],
                            f"rollout/{variant}_best_checkpoint_step": best["step"],
                        }
                    )
                for updates in ENDPOINTS:
                    (panel / "routers" / f"step_{updates:08d}.pt").unlink(missing_ok=True)
                atomic_json(
                    {"status": "complete", "step": step, "checkpoint_sha256": sha}, panel / "complete.json"
                )
        return root


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path, help="Student directory containing step_*.pt")
    parser.add_argument("--output", type=Path, help="Sweep results (default: RUN_DIR/router_sweep)")
    parser.add_argument(
        "--include-random",
        action="store_true",
        help="Simulate matched random packets if no matching training result exists",
    )
    parser.add_argument("--num-gpus", type=int, default=4)
    parser.add_argument("--workers-per-gpu", type=int, default=4)
    parser.add_argument("--episodes", type=int, default=200)
    args = parser.parse_args(argv)
    print(sweep(**vars(args)), flush=True)
