"""One asynchronous validation slot for an immutable compact student checkpoint."""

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

from stmem.evaluation.selection import random_packet_settings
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
        self.settings = random_packet_settings(cfg, family.upper(), cfg["model"]["budget"], self.execute)
        self.cfg["evaluation"].update(utility_routing=self.settings, split="val", video_cap=0, episode_count=self.count,
                                      validation_episode_total=self.episodes)
        protocol = {
            "family": family, "budget": cfg["model"]["budget"], "selection": "random_packet",
            "execute_actions": self.execute, "evaluation_seed": cfg["evaluation"]["seed"],
            "planned": [list(key) for key in planned_episodes(self.cfg)],
            "best_metric": "macro_success", "utility_routing": self.settings,
        }
        # Older random-frontier and fitted-router panels use different directories.
        # All training-side protocols share the same GPU lease.
        self.root = self.directory / "rollouts/random_packet"
        self.planned = protocol["planned"]
        self.root.mkdir(parents=True, exist_ok=True)
        self.lease_path = self.directory / "rollouts/.active.lock"
        self.lease_path.parent.mkdir(exist_ok=True)
        protocol_path = self.root / "protocol.json"
        if protocol_path.exists() and read_json(protocol_path) != protocol:
            raise ValueError("Periodic validation protocol changed for an existing run")
        if not protocol_path.exists():
            atomic_json(protocol, protocol_path)
        self.pending_path = self.root / "pending.json"
        pending = read_json(self.pending_path) if self.pending_path.exists() else {}
        self.pending = pending.get("step")
        self.process = None
        self.next_external_check = 0.0
        self.next_progress_read = 0.0
        self.last_episode_progress = None

    @contextmanager
    def _lease(self):
        # The child inherits the open file description at spawn. Closing our
        # copy leaves the lease held until the child exits, even across nodes.
        with self.lease_path.open("a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield None
            else:
                yield handle

    def _panel(self):
        return self.root / f"step_{self.pending:08d}"

    def _output(self):
        return self._panel() / "evaluation"

    def _command(self):
        panel = self._panel()
        return [
            sys.executable, "-u", "-m", "stmem.evaluation.parallel",
            "--config", str(panel / "config.json"), "--checkpoint", str(panel / "checkpoint.pt"),
            "--packet-selection", "random", "--output", str(self._output()), "--split", "val",
            "--method", self.family.upper(), "--episode-count", str(self.count), "--video-cap", "0",
            "--num-gpus", "1", "--workers-per-gpu", str(self.workers), "--threads-per-worker", "1",
            "--execute-actions", str(self.execute), "--budget", str(self.cfg["model"]["budget"]),
            "--resume",
        ]

    def _spawn(self, lease):
        from stmem.evaluation.devices import discover_devices, worker_device_environment

        device = discover_devices(self.gpu_index + 1)[self.gpu_index]
        env = dict(os.environ)
        for key in tuple(env):
            if key in {"RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "GROUP_RANK",
                       "MASTER_ADDR", "MASTER_PORT", "WANDB_RUN_ID", "WANDB_RESUME"} or key.startswith("TORCHELASTIC_"):
                env.pop(key)
        env.update(worker_device_environment(device))
        env.update(WANDB_MODE="disabled", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
        with (self._panel() / "evaluation.log").open("ab") as log:
            return subprocess.Popen(self._command(), env=env, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True, pass_fds=(lease.fileno(),))

    def _start_pending(self, lease, training_step):
        self.next_progress_read = 0.0
        try:
            self.process = self._spawn(lease)
        except (OSError, RuntimeError, ValueError) as error:
            self._collect(training_step, error=f"Could not launch evaluation: {error}")
            return
        print(json.dumps({"event": "rollout_started", "checkpoint_step": self.pending,
                          "phase": "random_packet", "output": str(self._panel()), "pid": self.process.pid}), flush=True)

    def _log_episode_progress(self, training_step, completed):
        key = (self.pending, completed)
        if self.last_episode_progress != key:
            self.tracker.log({
                "rollout_progress/checkpoint_step": self.pending,
                "rollout_progress/phase": "random_packet",
                "rollout_progress/episodes_completed": completed,
                "rollout_progress/episodes_planned": self.episodes,
                "rollout_progress/random_packet_percent": 100 * completed / self.episodes,
            }, step=training_step)
            self.last_episode_progress = key

    def _poll_episode_progress(self, training_step):
        # The coordinator publishes an atomic summary about every 15 seconds.
        # Bound shared filesystem reads while the training rank polls every update.
        if not self.tracker.enabled:
            return
        now = time.monotonic()
        if now < self.next_progress_read:
            return
        self.next_progress_read = now + 60.0
        try:
            overall = read_json(self._output() / "summary.json")["overall"]
            completed = overall["completed"]
            planned = overall["planned"]
        except (OSError, KeyError, TypeError, ValueError):
            # Missing or temporarily unreadable progress never blocks training.
            # _read_outcome validates the final report independently.
            return
        if planned == self.episodes and type(completed) is int and 0 <= completed <= self.episodes:
            self._log_episode_progress(training_step, completed)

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
                # A child from a previous allocation can still hold the GPU lease.
                atomic_json({"step": step, "status": "skipped_busy", "reason": "external_evaluator"},
                            panel / "result.json")
                self.tracker.log({"rollout/skipped_busy": 1}, step=step)
                return
            panel.mkdir(exist_ok=True)
            atomic_checkpoint_link(checkpoint, panel / "checkpoint.pt")
            atomic_json(self.cfg, panel / "config.json")
            atomic_json({"step": step}, self.pending_path)
            self.pending = step
            self._start_pending(lease, step)

    def _read_outcome(self, training_step):
        output = self._output()
        manifest_path = output / "manifest.json"
        marker, manifest = read_json(output / "complete.json"), read_json(manifest_path)
        summary = read_json(output / "summary.json")
        overall = summary["overall"]
        if (marker["status"] != "complete" or marker["manifest_sha256"] != file_sha256(manifest_path)
                or manifest["policy_checkpoint_step"] != self.pending or summary["status"] != "complete"
                or not overall["complete"] or overall["recorded"] != self.episodes
                or overall["planned"] != self.episodes or overall["errors"]):
            raise ValueError("Incomplete panel, infrastructure errors, or mismatched student step")
        value = float(summary["macro_success"])
        if not 0 <= value <= 1:
            raise ValueError("Invalid rollout success rate")
        result = {"step": self.pending, "observed_at_step": training_step,
                  "status": "complete", "macro_success": value, "successes": overall["successes"],
                  "episodes": self.episodes, "success_rate": overall["success_rate"], "timeouts": overall["timeouts"],
                  "checkpoint_sha256": manifest["policy_checkpoint_sha256"]}
        if (manifest["config"]["evaluation"]["utility_routing"] != self.settings
                or manifest["method"] != self.family.upper() or manifest["budget"] != self.cfg["model"]["budget"]
                or manifest["planned"] != self.planned or manifest["split"] != "val"
                or manifest["config"]["evaluation"]["seed"] != self.cfg["evaluation"]["seed"]
                or manifest["config"]["model"]["execute"] != self.execute
                or result["checkpoint_sha256"] != file_sha256(self._panel() / "checkpoint.pt")):
            raise ValueError("Random packet panel does not match the checkpoint, episode roster or selection protocol")
        return {**result, "variant": "random_packet", "selection": "random"}

    def _best(self, result):
        receipt = self.root / "best_rollout.json"
        previous = read_json(receipt) if receipt.exists() else None
        if previous is not None and previous["macro_success"] >= result["macro_success"]:
            return previous
        atomic_checkpoint_link(self._panel() / "checkpoint.pt", self.root / "best_rollout.pt")
        atomic_json(result, receipt)
        return result

    def _collect(self, training_step, *, error=None):
        step, panel = self.pending, self._panel()
        result = {"step": step, "observed_at_step": training_step}
        metrics = {"rollout/checkpoint_step": step}
        scope = "rollout/random_packet_"
        if error is None:
            try:
                result = self._read_outcome(training_step)
                best = self._best(result)
                self._log_episode_progress(training_step, result["episodes"])
                for key in ("macro_success", "success_rate", "episodes", "timeouts"):
                    metrics[scope + key] = result[key]
                self.tracker.summary({scope + "best_macro_success": best["macro_success"],
                                      scope + "best_checkpoint_step": best["step"]})
            except (OSError, KeyError, TypeError, ValueError) as exc:
                error = str(exc)
        if error is not None:
            result.update(status="failed", error=error, log=str(panel / "evaluation.log"))
        metrics[scope + "failed"] = int(error is not None)
        atomic_json(result, panel / "result.json")
        self.tracker.log(metrics, step=training_step)
        print(json.dumps({"event": "rollout_result", "phase": "random_packet", **result}), flush=True)
        self._release_panel()

    def _release_panel(self):
        panel = self._panel()
        (panel / "checkpoint.pt").unlink(missing_ok=True)
        self.pending_path.unlink(missing_ok=True)
        self.pending = None
        self.process = None

    def poll(self, training_step):
        """Nonblocking except when collecting durable results or relaunching on resume."""
        if self.pending is None:
            return
        self._poll_episode_progress(training_step)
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
            panel = self._panel()
            if (panel / "result.json").exists():
                self._release_panel()
                return
            marker = self._output() / "complete.json"
            if marker.exists():
                self._collect(training_step)
            elif not (os.environ.get("STMEM_STOP_FILE") and Path(os.environ["STMEM_STOP_FILE"]).exists()):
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
