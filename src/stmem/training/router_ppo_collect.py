"""Persistent GPU actors with durable, versioned complete-episode PPO batches."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

import torch

from stmem.config import digest
from stmem.training.checkpoints import atomic_json, atomic_save, file_sha256
from stmem.training.runtime import load_checkpoint
from stmem.training.router_ppo_manifest import episode_roster, verify_manifest


class CollectionInterrupted(Exception):
    pass


def transition_path(output, update, slot):
    return Path(output) / "rollouts" / f"update_{update:08d}" / f"episode_{slot:04d}.pt"


def validate_episode(payload, *, manifest_id, actor_sha256, episode):
    if (payload.get("manifest_id") != manifest_id or payload.get("actor_sha256") != actor_sha256
            or payload.get("episode") != episode):
        raise ValueError("Stored PPO episode came from a different scene, seed or actor version")
    result = payload["result"]
    if (result.get("task") != episode["task"] or result.get("episode_idx") != episode["episode_idx"]
            or result.get("split") != "train" or result.get("noise_seed") != episode["seed"]):
        raise ValueError("PPO result scene/split/noise identity differs")
    if result["status"] not in ("success", "fail", "timeout"):
        raise ValueError("Infrastructure errors cannot enter a PPO batch")
    if result.get("valid_training_rollout") is not True or result.get("error") or result.get("close_error"):
        raise ValueError("Infrastructure/policy errors cannot enter a PPO batch")
    reward = float(result["status"] == "success")
    for row in payload["transitions"]:
        if row.get("return") != reward:
            raise ValueError("PPO return differs from the original terminal outcome")
    return payload


class ActorPool:
    """One immutable behavior checkpoint per round; no asynchronous policy lag."""
    def __init__(self, manifest_path, output):
        from stmem.evaluation.devices import discover_devices, worker_device_environment
        from stmem.evaluation.parallel import cpu_assignments
        self.manifest_path, self.output = Path(manifest_path).resolve(), Path(output).resolve()
        self.manifest = verify_manifest(self.manifest_path)
        opts = self.manifest["options"]
        devices = discover_devices(opts["num_gpus"])
        cpus = cpu_assignments(os.sched_getaffinity(0), opts["actor_workers"], opts["threads_per_worker"])
        self.session = self.output / "actors" / uuid.uuid4().hex
        self.session.mkdir(parents=True)
        self.processes, self.logs = [], []
        repo = Path(__file__).resolve().parents[3]
        try:
            for i, affinity in enumerate(cpus):
                env = dict(os.environ)
                for key in tuple(env):
                    if key.startswith("STMEM_") or key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE"):
                        env.pop(key)
                env.update(worker_device_environment(devices[i % len(devices)]))
                env.update(PYTHONPATH=str(repo / "src"), WANDB_MODE="disabled", PYTHONFAULTHANDLER="1",
                           OMP_NUM_THREADS=str(opts["threads_per_worker"]),
                           MKL_NUM_THREADS=str(opts["threads_per_worker"]), OPENBLAS_NUM_THREADS="1",
                           NUMEXPR_NUM_THREADS="1")
                log = (self.session / f"worker_{i:03d}.log").open("a")
                self.logs.append(log)
                command = [sys.executable, "-u", "-m", "stmem.training.router_ppo_collect",
                           "--manifest", str(self.manifest_path), "--output", str(self.output),
                           "--session", str(self.session), "--worker", str(i),
                           "--cpus", ",".join(map(str, affinity))]
                self.processes.append(subprocess.Popen(command, cwd=repo, env=env, stdout=log,
                                                       stderr=log, start_new_session=True))
            atomic_json({"session": str(self.session), "devices": devices,
                         "workers": [{"pid": p.pid, "cpus": a} for p, a in zip(self.processes, cpus)]},
                        self.output / "allocation.json")
        except BaseException:
            self.close()
            raise

    def collect(self, update, checkpoint, *, stop_file=None, progress=None):
        actor_sha = file_sha256(checkpoint)
        roster = episode_roster(self.manifest, update)
        requests = []
        for i in range(len(self.processes)):
            request = {"manifest_id": self.manifest["experiment_id"], "update": update,
                       "checkpoint": str(Path(checkpoint).resolve()), "actor_sha256": actor_sha,
                       "episodes": roster[i::len(self.processes)]}
            request["id"] = digest(request)
            requests.append(request)
            atomic_json(request, self.session / f"request_{i:03d}.json")
        last_progress = 0.
        while True:
            if stop_file and Path(stop_file).exists():
                raise CollectionInterrupted()
            done = 0
            for i, process in enumerate(self.processes):
                error = self.session / f"error_{i:03d}.json"
                if error.exists():
                    raise RuntimeError(f"PPO actor {i} failed: {error.read_text()}; log: {self.session}/worker_{i:03d}.log")
                if process.poll() is not None:
                    raise RuntimeError(f"PPO actor {i} exited {process.returncode}; see {self.session}/worker_{i:03d}.log")
                receipt = self.session / f"done_{i:03d}.json"
                if receipt.exists() and json.loads(receipt.read_text()).get("request_id") == requests[i]["id"]:
                    done += 1
            if done == len(self.processes):
                break
            if progress is not None and time.monotonic() - last_progress >= 30:
                count = sum(transition_path(self.output, update, row["slot"]).is_file() for row in roster)
                progress(count, len(roster))
                last_progress = time.monotonic()
            time.sleep(.5)
        payloads = []
        for episode in roster:
            payload = load_checkpoint(transition_path(self.output, update, episode["slot"]))
            validate_episode(payload, manifest_id=self.manifest["experiment_id"], actor_sha256=actor_sha,
                             episode=episode)
            payloads.append(payload)
        return payloads

    def close(self):
        for process in self.processes:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        deadline = time.monotonic() + 5
        for process in self.processes:
            try:
                process.wait(timeout=max(0., deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
        for log in self.logs:
            log.close()


def actor_worker(args):
    import traceback
    from stmem.training.router_ppo_core import initialize_actor_critic
    from stmem.training.router_ppo_rollout import run_training_episode
    from stmem.training.runtime import load_policy
    from stmem.vision.frozen import FrozenCLIPFeatures, resolve_visual_features

    affinity = set(map(int, args.cpus.split(",")))
    if not affinity or not affinity.issubset(os.sched_getaffinity(0)):
        raise ValueError("PPO worker CPU binding outside allocation")
    os.sched_setaffinity(0, affinity)
    manifest = verify_manifest(args.manifest)
    opts, cfg, deps = manifest["options"], manifest["configuration"], manifest["dependencies"]
    torch.set_num_threads(opts["threads_per_worker"])
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_device(0)
    policy, _ = load_policy(deps["student"]["path"], "cuda:0")
    policy.eval().requires_grad_(False)
    model, _ = initialize_actor_critic(deps["initial_router"]["path"], deps["student"]["sha256"],
                                       opts["reader"], "cuda:0")
    model.eval().requires_grad_(False)
    extractor = (FrozenCLIPFeatures(cfg, device="cuda:0")
                 if resolve_visual_features(cfg)["mode"] != "xyzrgb" else None)
    request_path = args.session / f"request_{args.worker:03d}.json"
    last_request = None
    try:
        while True:
            if not request_path.exists():
                time.sleep(.25)
                continue
            request = json.loads(request_path.read_text())
            if request["id"] == last_request:
                time.sleep(.25)
                continue
            expected_episodes = episode_roster(manifest, request["update"])[args.worker::opts["actor_workers"]]
            if (request["id"] != digest({key: value for key, value in request.items() if key != "id"})
                    or request["episodes"] != expected_episodes
                    or request["manifest_id"] != manifest["experiment_id"]
                    or file_sha256(request["checkpoint"]) != request["actor_sha256"]):
                raise ValueError("PPO request actor or training episode identity changed")
            state = load_checkpoint(request["checkpoint"])
            if state["ppo_manifest_id"] != manifest["experiment_id"] or state["step"] != request["update"] - 1:
                raise ValueError("PPO collection must use the previous completed round")
            model.actor.load_state_dict(state["model"], strict=True)
            model.critic.load_state_dict(state["critic"], strict=True)
            for episode in request["episodes"]:
                path = transition_path(args.output, request["update"], episode["slot"])
                if path.exists():
                    validate_episode(load_checkpoint(path), manifest_id=manifest["experiment_id"],
                                     actor_sha256=request["actor_sha256"], episode=episode)
                    continue
                started = time.monotonic()
                data = run_training_episode(
                    policy, cfg, model, manifest["utility_protocol"], opts["reader"],
                    manifest["utility_protocol"]["budget"], task=episode["task"],
                    episode_idx=episode["episode_idx"], seed=episode["seed"],
                    temperature=opts["temperature"], render_device="cuda:0", feature_extractor=extractor,
                )
                payload = {**data, "manifest_id": manifest["experiment_id"],
                           "actor_sha256": request["actor_sha256"], "episode": episode}
                result = data["result"]
                # Preserve native/simulator failures for diagnosis; never replace
                # a failed training scene with another one or call it reward zero.
                if not result.get("valid_training_rollout", False):
                    atomic_json({"episode": episode, "result": result}, path.with_suffix(".error.json"))
                    raise RuntimeError(f"Invalid PPO rollout: {result.get('status')}: {result.get('error')}")
                validate_episode(payload, manifest_id=manifest["experiment_id"],
                                 actor_sha256=request["actor_sha256"], episode=episode)
                atomic_save(payload, path, keep_previous=False)
                summary = {k: v for k, v in result.items() if k not in ("actions", "decisions")}
                atomic_json({"episode": episode, "actor_sha256": request["actor_sha256"],
                             "trajectory_sha256": file_sha256(path), "result": summary,
                             "packet_actions": len(data["transitions"])}, path.with_suffix(".json"))
                print(json.dumps({"event": "ppo_episode_complete", "worker": args.worker,
                                  "update": request["update"], "slot": episode["slot"],
                                  "task": episode["task"], "status": result["status"],
                                  "packet_actions": len(data["transitions"]),
                                  "seconds": time.monotonic() - started}), flush=True)
            last_request = request["id"]
            atomic_json({"request_id": last_request, "episodes": len(request["episodes"])},
                        args.session / f"done_{args.worker:03d}.json")
    except BaseException as error:
        atomic_json({"request_id": last_request, "error": f"{type(error).__name__}: {error}",
                     "traceback": traceback.format_exc()}, args.session / f"error_{args.worker:03d}.json")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "output", "session"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--worker", type=int, required=True)
    parser.add_argument("--cpus", required=True)
    actor_worker(parser.parse_args())


if __name__ == "__main__":
    main()
