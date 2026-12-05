"""One asynchronous, checkpoint-bound validation panel for a single compact training run."""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from stmem.evaluation.workload import planned_episodes
from stmem.training.checkpoints import atomic_checkpoint_link, atomic_json, file_sha256


def read_json(path: Path):
    return json.loads(path.read_text())


class PeriodicRollouts:
    """Rank zero owns the scheduler; the subprocess owns its GPU/renderer and lock.

    The pending record and immutable snapshot let a new allocation recover an
    unfinished panel. A surviving coordinator retains its lock across trainer
    restarts. Completed, error-free panels alone enter best-checkpoint selection.
    """

    def __init__(self, cfg, directory, tracker, *, family):
        self.directory = Path(directory).resolve()
        self.root = self.directory / "rollouts"
        self.tracker = tracker
        self.family = family
        options = cfg["training"]["periodic_rollouts"]
        self.every_steps = options.get("every_steps", 2000)
        self.episodes = options.get("episodes", 200)
        self.workers = options.get("workers", 4)
        self.gpu_index = options.get("gpu_index", 0)
        self.execute = options.get("execute_actions", 8)
        if family not in ("tree", "flat") or cfg.get("stage") != "compact":
            raise ValueError("Periodic random-reader validation requires a TREE or FLAT compact student")
        if cfg["data"].get("synthetic"):
            raise ValueError("Periodic closed-loop validation requires a real training run")
        if any(type(x) is not int or x < 1 for x in
               (self.every_steps, self.episodes, self.workers, self.execute)):
            raise ValueError("Rollout interval, total episodes, workers and executed targets must be positive integers")
        if type(self.gpu_index) is not int or self.gpu_index < 0:
            raise ValueError("Rollout gpu_index must be a nonnegative visible device index")
        if self.execute > cfg["model"]["horizon"]:
            raise ValueError("Rollout execute_actions exceeds the decoded horizon")
        self.cfg = deepcopy(cfg)
        self.cfg.setdefault("tracking", {})["enabled"] = False
        self.count = math.ceil(self.episodes / max(1, len(cfg["data"]["tasks"])))
        self.cfg["evaluation"].update(split="val", video_cap=0, episode_count=self.count,
                                      validation_episode_total=self.episodes)
        protocol = {
            "family": family, "budget": cfg["model"]["budget"], "selection": "random",
            "execute_actions": self.execute, "evaluation_seed": cfg["evaluation"]["seed"],
            "planned": [list(key) for key in planned_episodes(self.cfg)],
            "best_metric": "macro_success",
        }
        self.root.mkdir(parents=True, exist_ok=True)
        protocol_path = self.root / "protocol.json"
        if protocol_path.exists() and read_json(protocol_path) != protocol:
            raise ValueError("Periodic validation protocol changed for an existing run")
        if not protocol_path.exists():
            atomic_json(protocol, protocol_path)
        self.pending_path = self.root / "pending.json"
        self.pending = read_json(self.pending_path)["step"] if self.pending_path.exists() else None
        self.process = None
        self.next_external_check = 0.0

    @contextmanager
    def _lease(self):
        # The child inherits the open file description at spawn. Closing our
        # copy leaves the lease held until the child exits, even across nodes.
        with (self.root / ".active.lock").open("a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield None
            else:
                yield handle

    def _panel(self):
        return self.root / f"step_{self.pending:08d}"

    def _spawn(self, lease):
        from stmem.evaluation.devices import discover_devices, worker_device_environment

        panel = self._panel()
        output = panel / "evaluation"
        # --resume reuses validated shard manifests/episode files on preemption.
        command = [
            sys.executable, "-u", "-m", "stmem.evaluation.parallel",
            "--config", str(panel / "config.json"), "--checkpoint", str(panel / "checkpoint.pt"),
            "--output", str(output), "--split", "val", "--method", self.family.upper(),
            "--selection-family", self.family, "--episode-count", str(self.count), "--video-cap", "0",
            "--num-gpus", "1", "--workers-per-gpu", str(self.workers), "--threads-per-worker", "1",
            "--execute-actions", str(self.execute), "--budget", str(self.cfg["model"]["budget"]),
            "--resume",
        ]
        device = discover_devices(self.gpu_index + 1)[self.gpu_index]
        env = dict(os.environ)
        for key in tuple(env):
            if key in {"RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "GROUP_RANK",
                       "MASTER_ADDR", "MASTER_PORT", "WANDB_RUN_ID", "WANDB_RESUME"} or key.startswith("TORCHELASTIC_"):
                env.pop(key)
        env.update(worker_device_environment(device))
        env.update(WANDB_MODE="disabled", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
        with (panel / "evaluation.log").open("ab") as log:
            return subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True, pass_fds=(lease.fileno(),))

    def _start_pending(self, lease, training_step):
        try:
            self.process = self._spawn(lease)
        except (OSError, RuntimeError, ValueError) as error:
            self._collect(training_step, error=f"Could not launch evaluation: {error}")
            return
        print(json.dumps({"event": "rollout_started", "checkpoint_step": self.pending,
                          "output": str(self._panel()), "pid": self.process.pid}), flush=True)

    def maybe_start(self, step, checkpoint):
        """Call after rank zero has atomically committed last.pt for this exact step."""
        if step <= 0 or step % self.every_steps:
            return
        self.poll(step)
        if self.pending == step:
            return
        panel = self.root / f"step_{step:08d}"
        if (panel / "result.json").exists():
            return
        if self.pending is not None:
            atomic_json({"step": step, "status": "skipped_busy", "pending_checkpoint_step": self.pending},
                        panel / "result.json")
            self.tracker.log({"rollout/skipped_busy": 1, "rollout/pending_checkpoint_step": self.pending}, step=step)
            print(json.dumps({"event": "rollout_skipped_busy", "step": step,
                              "active_checkpoint_step": self.pending}), flush=True)
            return
        with self._lease() as lease:
            if lease is None:
                return
            panel.mkdir(exist_ok=True)
            atomic_checkpoint_link(checkpoint, panel / "checkpoint.pt")
            atomic_json(self.cfg, panel / "config.json")
            atomic_json({"step": step}, self.pending_path)
            self.pending = step
            self._start_pending(lease, step)

    def _collect(self, training_step, *, error=None):
        step, panel = self.pending, self._panel()
        output = panel / "evaluation"
        if error is None:
            try:
                marker = read_json(output / "complete.json")
                manifest = read_json(output / "manifest.json")
                summary = read_json(output / "summary.json")
                overall = summary["overall"]
                if (marker["status"] != "complete"
                        or marker["manifest_sha256"] != file_sha256(output / "manifest.json")
                        or manifest["policy_checkpoint_step"] != step or summary["status"] != "complete"
                        or not overall["complete"] or overall["recorded"] != self.episodes
                        or overall["planned"] != self.episodes or overall["errors"]):
                    raise ValueError("Panel incomplete, contains infrastructure errors, or has mismatched checkpoint identity")
                value = float(summary["macro_success"])
                if not 0 <= value <= 1:
                    raise ValueError("Invalid rollout success rate")
            except (OSError, KeyError, TypeError, ValueError) as exc:
                error = str(exc)
        result = {"step": step, "observed_at_step": training_step}
        metrics = {"rollout/checkpoint_step": step, "rollout/failed": int(error is not None)}
        if error is not None:
            result.update(status="failed", error=error, log=str(panel / "evaluation.log"))
        else:
            result.update(status="complete", macro_success=value, successes=overall["successes"],
                          episodes=self.episodes, success_rate=overall["success_rate"], timeouts=overall["timeouts"],
                          checkpoint_sha256=manifest["policy_checkpoint_sha256"])
            best_path = self.directory / "best_rollout.json"
            best = read_json(best_path) if best_path.exists() else None
            if best is None or value > best["macro_success"]:
                snapshot = panel / "checkpoint.pt"
                if file_sha256(snapshot) != result["checkpoint_sha256"]:
                    raise ValueError(f"Periodic rollout checkpoint changed: {snapshot}")
                atomic_checkpoint_link(snapshot, self.directory / "best_rollout.pt")
                atomic_json(result, best_path)
                best = result
            metrics.update({"rollout/macro_success": value, "rollout/success_rate": overall["success_rate"],
                            "rollout/episodes": self.episodes, "rollout/timeouts": overall["timeouts"]})
            self.tracker.summary({"rollout/best_macro_success": best["macro_success"],
                                  "rollout/best_checkpoint_step": best["step"]})
        atomic_json(result, panel / "result.json")
        self.tracker.log(metrics, step=training_step)
        print(json.dumps({"event": "rollout_result", **result}), flush=True)
        self.pending_path.unlink(missing_ok=True)
        (panel / "checkpoint.pt").unlink(missing_ok=True)
        self.pending = None
        self.process = None

    def poll(self, training_step):
        """Nonblocking except when collecting durable results or relaunching on resume."""
        if self.pending is None:
            return
        if self.process is not None:
            code = self.process.poll()
            if code is not None:
                # The batch signal wrapper creates this file at preemption.
                # Keep the snapshot and every completed episode for the next allocation.
                stop_file = os.environ.get("STMEM_STOP_FILE")
                if code and stop_file and Path(stop_file).exists():
                    return
                self._collect(training_step, error=None if code == 0 else f"Evaluation process exited {code}")
            return
        # Recovery after the training process or allocation was interrupted.
        if time.monotonic() < self.next_external_check:
            return
        self.next_external_check = time.monotonic() + 5.0
        with self._lease() as lease:
            if lease is None:
                return
            if (self._panel() / "evaluation" / "complete.json").exists():
                self._collect(training_step)
            else:
                self._start_pending(lease, training_step)

    def finish(self, training_step):
        """Drain a final in-flight panel at normal training completion."""
        while self.pending is not None:
            stop_file = os.environ.get("STMEM_STOP_FILE")
            if stop_file and Path(stop_file).exists():
                # Training may already have reached its target when the job receives the stop.
                # Try harvesting a just-finished panel before exiting the allocation.
                self.poll(training_step)
                return self.pending is None
            self.poll(training_step)
            if self.process is not None:
                try:
                    self.process.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass
            elif self.pending is not None:
                time.sleep(1)
        return True

    def close(self):
        """At preemption/failure, keep the pending snapshot and completed shards for resume."""
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()  # coordinator handles SIGTERM and joins its renderer workers
            self.process.wait()
