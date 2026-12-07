"""One asynchronous validation slot for an immutable compact student checkpoint."""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from stmem.evaluation.workload import planned_episodes
from stmem.training.checkpoints import atomic_checkpoint_link, atomic_json, file_sha256


def read_json(path: Path):
    return json.loads(path.read_text())


def router_rollout_root(directory, fit_labels=None):
    root = Path(directory) / "router_rollouts"
    if fit_labels is None:
        return root
    if type(fit_labels) is not int or fit_labels < 1:
        raise ValueError("Router fit label budget must be a positive integer")
    return root / f"labels_{fit_labels}"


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
        self.routers = options.get("router_evaluation", False)
        if type(self.routers) is not bool:
            raise ValueError("periodic_rollouts.router_evaluation must be boolean")
        self.phases = ("fit", "random_packet", "router_5k", "router_10k") if self.routers else ("random",)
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
        if self.routers:
            from stmem.training.periodic_router_fit import fit_protocol
            self.cfg["evaluation"].pop("utility_routing", None)
            protocol.update(selection="packet", phases=list(self.phases), router_fit=fit_protocol(self.cfg))
        self.fit_labels = protocol.get("router_fit", {}).get("fit_labels")
        self.root = (router_rollout_root(self.directory, self.fit_labels) if self.routers
                     else self.directory / "rollouts")
        # A new fit budget has its own pending evaluations and best pairs. All
        # generations still share one lease on the GPU used during training.
        self.best_directory = self.root if self.fit_labels is not None else self.directory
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
        self.phase = pending.get("phase", self.phases[0])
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

    def _router(self):
        updates = 10000 if self.phase == "router_10k" else 5000
        return self._panel() / "routers" / f"step_{updates:08d}.pt"

    def _output(self):
        return self._panel() / (self.phase if self.routers else "evaluation")

    def _command(self):
        panel = self._panel()
        common = ["--config", str(panel / "config.json"), "--checkpoint", str(panel / "checkpoint.pt")]
        if self.phase == "fit":
            return [sys.executable, "-u", "-m", "stmem.training.periodic_router_fit", *common,
                    "--output", str(panel / "routers")]
        # --resume reuses validated shard manifests/episode files on preemption.
        selection = (["--router-checkpoint", str(self._router()), "--packet-selection",
                      "random" if self.phase == "random_packet" else "learned"]
                     if self.routers else ["--selection-family", self.family])
        return [
            sys.executable, "-u", "-m", "stmem.evaluation.parallel", *common, *selection,
            "--output", str(self._output()), "--split", "val", "--method", self.family.upper(),
            "--episode-count", str(self.count), "--video-cap", "0",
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
                          "phase": self.phase, "output": str(self._panel()), "pid": self.process.pid}), flush=True)

    def _log_episode_progress(self, training_step, completed):
        key = (self.pending, self.phase, completed)
        if self.last_episode_progress != key:
            self.tracker.log({
                "rollout_progress/checkpoint_step": self.pending,
                "rollout_progress/phase": self.phase,
                "rollout_progress/episodes_completed": completed,
                "rollout_progress/episodes_planned": self.episodes,
                f"rollout_progress/{self.phase}_percent": 100 * completed / self.episodes,
            }, step=training_step)
            self.last_episode_progress = key

    def _poll_episode_progress(self, training_step):
        # The coordinator publishes an atomic summary about every 15 seconds.
        # Bound shared filesystem reads while the training rank polls every update.
        if self.phase == "fit" or not self.tracker.enabled:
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
                # This also covers a still-running legacy random-frontier evaluator
                # when the trainer restarts with the packet comparison enabled.
                atomic_json({"step": step, "status": "skipped_busy", "reason": "external_evaluator"},
                            panel / "result.json")
                self.tracker.log({"rollout/skipped_busy": 1}, step=step)
                return
            panel.mkdir(exist_ok=True)
            atomic_checkpoint_link(checkpoint, panel / "checkpoint.pt")
            atomic_json(self.cfg, panel / "config.json")
            self.phase = self.phases[0]
            atomic_json({"step": step, "phase": self.phase}, self.pending_path)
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
        if self.routers:
            # The random arm receives the 5k endpoint for protocol identity only.
            fit = read_json(self._panel() / "routers/fit.json")
            result["candidate_labels"] = self._fit_label_count(fit)
            if self.fit_labels is not None:
                result["fit_labels_requested"] = self.fit_labels
            updates = 10000 if self.phase == "router_10k" else 5000
            settings = manifest["config"]["evaluation"]["utility_routing"]
            expected_selection = "random" if self.phase == "random_packet" else "learned"
            if (settings["controller"] != "packet" or settings["selection"] != expected_selection
                    or manifest["method"] != self.family.upper() or manifest["budget"] != self.cfg["model"]["budget"]
                    or manifest["planned"] != self.planned or manifest["split"] != "val"
                    or manifest["config"]["evaluation"]["seed"] != self.cfg["evaluation"]["seed"]
                    or manifest["config"]["model"]["execute"] != self.execute
                    or result["checkpoint_sha256"] != fit["student_sha256"]
                    or manifest["checkpoints"][str(self._router())] != fit["router_sha256"][str(updates)]):
                raise ValueError("Router panel manifest differs from frozen checkpoint, roster or routing protocol")
            result.update(variant=self.phase, selection=expected_selection,
                          router_sha256=fit["router_sha256"][str(updates)], router_updates=updates)
        return result

    def _fit_label_count(self, fit):
        count = fit["labels"]["candidate_labels"]
        if type(count) is not int or count < 1:
            raise ValueError("Router fit receipt has an invalid candidate label count")
        if self.fit_labels is not None:
            if count != self.fit_labels or fit["identity"]["protocol"].get("fit_labels") != self.fit_labels:
                raise ValueError(f"Router fit receipt does not match the requested {self.fit_labels} labels")
        return count

    def _best(self, result):
        snapshot = self._panel() / "checkpoint.pt"
        name = f"best_{self.phase}" if self.routers else "best_rollout"
        receipt = self.best_directory / f"{name}.json"
        previous = read_json(receipt) if receipt.exists() else None
        if previous is not None and previous["macro_success"] >= result["macro_success"]:
            return previous
        if file_sha256(snapshot) != result["checkpoint_sha256"]:
            raise ValueError("Snapshot changed before best rollout promotion")
        selected = dict(result)
        if self.phase in ("router_5k", "router_10k"):
            if file_sha256(self._router()) != result["router_sha256"]:
                raise ValueError("Router changed before best rollout promotion")
            # Publish both immutable files first, then switch the authoritative receipt.
            pair = self._panel() / f"best_{self.phase}"
            atomic_checkpoint_link(snapshot, pair / "student.pt")
            atomic_checkpoint_link(self._router(), pair / "router.pt")
            selected.update(student_path=str((pair / "student.pt").relative_to(self.best_directory)),
                            router_path=str((pair / "router.pt").relative_to(self.best_directory)))
        else:
            atomic_checkpoint_link(snapshot, self.best_directory / f"{name}.pt")
        atomic_json(selected, receipt)
        if self.phase in ("router_5k", "router_10k") and previous is not None:
            old_pair = self.root / f"step_{previous['step']:08d}" / f"best_{self.phase}"
            if old_pair != pair and old_pair.exists():
                shutil.rmtree(old_pair)
        return selected

    def _collect(self, training_step, *, error=None):
        step, panel = self.pending, self._panel()
        result = {"step": step, "observed_at_step": training_step}
        metrics = {"rollout/checkpoint_step": step}
        if self.fit_labels is not None:
            metrics["rollout/fit_labels_requested"] = self.fit_labels
            result["fit_labels_requested"] = self.fit_labels
        scope = f"rollout/{self.phase}_" if self.routers else "rollout/"
        if error is None:
            try:
                if self.phase == "fit":
                    fit = read_json(panel / "routers/fit.json")
                    if (fit["status"] != "complete" or fit["student_sha256"] != file_sha256(panel / "checkpoint.pt")
                            or any(fit["router_sha256"][str(k)] != file_sha256(panel / f"routers/step_{k:08d}.pt")
                                   for k in (5000, 10000))):
                        raise ValueError("Router training left incomplete or mismatched endpoints")
                    count = self._fit_label_count(fit)
                    result.update(status="complete", candidate_labels=count)
                    metrics["rollout/fit_candidate_labels"] = count
                else:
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
        if self.routers:
            atomic_json(result, panel / f"{self.phase}_result.json")
        self.tracker.log(metrics, step=training_step)
        print(json.dumps({"event": "rollout_result", "phase": self.phase, **result}), flush=True)
        self.process = None
        # The next phase is recoverable as soon as its pending record is committed.
        # One failed simulation arm does not discard another completed arm.
        i = self.phases.index(self.phase)
        if i + 1 < len(self.phases) and not (self.phase == "fit" and error is not None):
            self.phase = self.phases[i + 1]
            atomic_json({"step": step, "phase": self.phase}, self.pending_path)
            self.next_external_check = 0.0
            return
        if self.routers:
            phases = {phase: read_json(panel / f"{phase}_result.json")
                      for phase in self.phases if (panel / f"{phase}_result.json").is_file()}
            status = "complete" if all(item["status"] == "complete" for item in phases.values()) else "failed"
            result = {"step": step, "observed_at_step": training_step, "status": status, "phases": phases}
            if self.fit_labels is not None:
                result["fit_labels_requested"] = self.fit_labels
        atomic_json(result, panel / "result.json")
        self._release_panel()

    def _release_panel(self):
        panel = self._panel()
        if self.routers:
            for updates in (5000, 10000):
                (panel / f"routers/step_{updates:08d}.pt").unlink(missing_ok=True)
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
            marker = panel / "routers/fit.json" if self.phase == "fit" else self._output() / "complete.json"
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
