"""On-policy packet decisions over the existing causal, exact-coverage archive.

Only the discrete memory allocation is stochastic here. The frozen flow policy,
its observation cadence, and its independent decoder-noise stream are preserved.
Episode outcomes are rewards, never inputs to the actor or critic.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch

from stmem.data.center_sampling import center_counts, center_sampler_settings
from stmem.data.hierarchy_cache import PAYLOAD_FIELDS
from stmem.data.pointcloud import point_sampler_settings
from stmem.evaluation.robomme_adapter import RoboMMEAdapter
from stmem.evaluation.runner import OnlinePolicy, run_episode
from stmem.evaluation.utility_router import LiveIndexedArchive, record_columns
from stmem.memory.frontier import Selection
from stmem.memory.records import record_bytes
from stmem.memory.utility_routing import candidate_features, query_features, route
from stmem.training.packed_context import _take, columns_bank


class StochasticPacketRouter:
    """Sample equal-cost packets and retain detached observable PPO transitions.

    The actor-critic must be an immutable rollout snapshot. Singleton proposals
    are retained for value fitting/accounting; they have no actor choice to train.
    """

    ppo_training_controller = True

    def __init__(self, actor_critic, *, reader, budget, protocol, temperature=0.25):
        if reader not in ("TREE", "FLAT"):
            raise ValueError("PPO packet reader must be TREE or FLAT")
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
            raise ValueError("PPO history budget must be a positive integer")
        if budget != protocol["budget"]:
            raise ValueError("PPO history budget must match its frozen utility protocol")
        for key in ("candidate_limit", "packet_max_cost"):
            if isinstance(protocol[key], bool) or not isinstance(protocol[key], int) or protocol[key] < 1:
                raise ValueError(f"PPO {key} must be a positive integer")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("PPO sampling temperature must be finite and positive")
        if actor_critic.training or any(parameter.requires_grad for parameter in actor_critic.parameters()):
            raise ValueError("PPO rollout actor-critic must be frozen and in evaluation mode")
        self.actor_critic = actor_critic
        self.reader, self.budget = reader, budget
        self.protocol, self.temperature = dict(protocol), float(temperature)
        self.width = actor_critic.actor.width
        self.reset()

    def reset(self):
        self.transitions = []
        self.replan_index = 0
        self.transferred_bytes = 0

    @torch.no_grad()
    def select(self, evidence, *, seed):
        started = time.perf_counter()
        if self.actor_critic.training or any(p.requires_grad for p in self.actor_critic.parameters()):
            raise ValueError("PPO rollout actor-critic changed its frozen evaluation state")
        clocks = torch.tensor([evidence.clocks.get("conditioning", 0.),
                               evidence.clocks.get("execution", 0.)], dtype=torch.float32)
        live = LiveIndexedArchive(evidence.archive, self.width, clocks)
        current = columns_bank(record_columns(evidence.current_records, self.width), clocks, self.width)
        text = evidence.text.detach().float().cpu()
        input_transfer = sum(getattr(record, key).numel() * 4
                             for record in (*live.records, *evidence.current_records)
                             for key in PAYLOAD_FIELDS if getattr(record, key).device.type != "cpu")
        if evidence.text.device.type != "cpu":
            input_transfer += evidence.text.numel() * 4
        index_seconds = time.perf_counter() - started
        device = next(self.actor_critic.parameters()).device
        # A private CPU generator avoids consuming the action decoder's RNG or
        # the worker's global Torch state, even when actor inference uses CUDA.
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        transferred, hydrated = 0, 0
        route_transitions = []

        def score(context, packets):
            nonlocal transferred, hydrated
            cost = packets[0]["cost"]
            if any(packet["cost"] != cost for packet in packets):
                raise ValueError("PPO packet candidates must have equal actual token cost")
            query = query_features(current, text, live.bank(context), clocks,
                                   width=self.width, budget=self.budget, packet_cost=cost)
            columns = _take(live.columns, np.asarray([packet["region"] for packet in packets], dtype=np.int64))
            candidates = candidate_features(columns, width=self.width, cost=cost, budget=self.budget)
            query = query.detach().to(device="cpu", dtype=torch.float32).clone()
            candidates = candidates.detach().to(device="cpu", dtype=torch.float32).clone()
            mask = torch.ones((1, len(packets)), dtype=torch.bool, device=device)
            # PPO updates recompute these probabilities in FP32. An enclosing
            # flow-policy autocast context must not alter the behavior policy.
            with torch.autocast(device.type, enabled=False):
                distribution, values = self.actor_critic.distribution(
                    query.to(device)[None], candidates.to(device)[None], mask,
                    temperature=self.temperature,
                )
            probabilities = distribution.probs.detach().float().cpu()
            if probabilities.shape != (1, len(packets)) or values.shape != (1,):
                raise ValueError("PPO actor-critic returned incorrectly shaped probabilities/value")
            if not torch.isfinite(probabilities).all() or not torch.isfinite(values).all():
                raise FloatingPointError("PPO actor-critic emitted nonfinite probabilities/value")
            selected = int(torch.multinomial(probabilities[0], 1, generator=generator).item())
            old_logp = float(distribution.log_prob(torch.tensor([selected], device=device)).item())
            if not math.isfinite(old_logp):
                raise FloatingPointError("PPO sampled action has nonfinite log probability")
            route_transitions.append({
                "query": query,
                "candidates": candidates,
                "action": selected,
                "old_logp": old_logp,
                "old_value": float(values[0].item()),
                "candidate_ids": [packet["candidate_id"] for packet in packets],
                "context_id": context["context_id"],
                "replan_index": self.replan_index,
                "route_step": len(route_transitions),
                "singleton": len(packets) == 1,
                "packet_cost": cost,
                "before_count": context["token_count"],
            })
            hydrated += context["token_count"] + len(packets)
            if device.type != "cpu":
                transferred += 4 * (query.numel() + candidates.numel()) + mask.numel()
            # The canonical route chooses argmax. A sampled one-hot score keeps
            # its packet construction and coverage validation unchanged.
            scores = np.zeros(len(packets), dtype=np.float64)
            scores[selected] = 1.
            return scores

        context, work = route(live.archive, self.reader, self.budget, score, seed=int(seed),
                              candidate_limit=self.protocol["candidate_limit"],
                              packet_max_cost=self.protocol["packet_max_cost"], mode="packet")
        records = live.selected_records(context)
        if len(route_transitions) != len(work["steps"]):
            raise AssertionError("PPO transition count differs from actual packet allocations")
        for transition, step in zip(route_transitions, work["steps"], strict=True):
            if (transition["context_id"] != step["before"]
                    or transition["candidate_ids"][transition["action"]] != step["candidate_id"]):
                raise AssertionError("PPO sampled action differs from the executed memory allocation")
        self.transitions.extend(route_transitions)
        self.replan_index += 1
        self.transferred_bytes += input_transfer + transferred
        stats = {f"utility_{key}": value for key, value in work.items() if key != "steps"}
        stats.update(utility_index_seconds=index_seconds, utility_index_bytes=live.index_bytes,
                     utility_index_payload_bytes=live.payload_bytes,
                     utility_index_record_count=len(live.records),
                     utility_input_transfer_bytes=input_transfer,
                     utility_scoring_transfer_bytes=transferred,
                     utility_routing_transferred_bytes=input_transfer + transferred,
                     utility_routing_transferred_bytes_cumulative=self.transferred_bytes,
                     utility_feature_records_fetched=hydrated, utility_selection="stochastic_ppo",
                     utility_route_decisions=len(route_transitions),
                     utility_total_selection_seconds=time.perf_counter() - started,
                     ppo_singleton_decisions=sum(row["singleton"] for row in route_transitions),
                     ppo_temperature=self.temperature,
                     nodes_scored=work["candidates_scored"], active_tokens=len(records),
                     records_fetched=len(records), selected_payload_bytes=record_bytes(records),
                     selected_leaves=sum(record.count == 1 for record in records))
        return Selection(records, stats)


def run_training_episode(policy, cfg, actor_critic, protocol, reader, budget, task,
                         episode_idx, seed, temperature=0.25, render_device="cuda:0",
                         *, feature_extractor=None):
    """Run one declared training scene, with no simulator state in router inputs.

    Pass a preloaded feature extractor to reuse frozen CLIP across episodes.
    Environment-horizon timeouts are valid zero-reward outcomes. Wall-clock
    timeouts, simulator failures, and policy errors invalidate the whole rollout:
    no transitions/returns are emitted and the coordinator must abort that fixed
    batch rather than silently replace its failed episode with another scene.
    """
    if cfg["evaluation"]["split"] != "train":
        raise ValueError("PPO rollout collection requires the official training split")
    if task not in cfg["data"]["tasks"]:
        raise ValueError("PPO rollout task is outside its declared training tasks")
    if isinstance(episode_idx, bool) or not isinstance(episode_idx, int) or episode_idx < 0:
        raise ValueError("PPO training episode index must be a nonnegative integer")
    if (cfg["model"]["execute"] != protocol["execute_targets"]
            or cfg["model"]["flow_steps"] != protocol["flow_steps"]):
        raise ValueError("PPO rollouts must preserve frozen execution and integration settings")
    if policy.training or any(parameter.requires_grad for parameter in policy.parameters()):
        raise ValueError("PPO flow policy must be frozen and in evaluation mode")
    controller = StochasticPacketRouter(actor_critic, reader=reader, budget=budget,
                                        protocol=protocol, temperature=temperature)
    adapter = None
    result = {"task": task, "episode_idx": episode_idx, "split": "train", "method": reader,
              "budget": budget, "noise_seed": seed, "status": "infrastructure_error",
              "error": None, "actions": [], "decisions": []}
    started = time.perf_counter()
    try:
        if feature_extractor is None:
            from stmem.vision.frozen import FrozenCLIPFeatures, resolve_visual_features

            if resolve_visual_features(cfg)["mode"] != "xyzrgb":
                feature_extractor = FrozenCLIPFeatures(cfg, device=policy.device)
        online = OnlinePolicy(policy, cfg, reader, budget, routing_controller=controller)
        adapter = RoboMMEAdapter(
            task, episode_idx, "train", points=cfg["model"]["points"],
            max_steps=cfg["evaluation"]["max_steps"], crop=cfg["geometry"]["crop"],
            voxel_size=cfg["geometry"]["voxel_size"], max_depth_m=cfg["geometry"]["max_depth"],
            point_sampling=point_sampler_settings(cfg), center_sampling=center_sampler_settings(cfg),
            center_counts=center_counts(cfg), feature_extractor=feature_extractor,
            observation_stride=cfg["data"].get("observation_stride", 1),
            include_conditioning=cfg["model"].get("history_mode", "full") != "none",
            render_device=render_device,
        )
        result = run_episode(adapter, online, task=task, episode_idx=episode_idx, split="train",
                             seed=seed, timeout_seconds=cfg["evaluation"]["timeout_seconds"])
        if result["status"] == "timeout" and result.get("error"):
            # The shared runner distinguishes a wall timeout with its error;
            # actual simulator truncations have status timeout and no error.
            result["status"] = "infrastructure_error"
            result["wall_clock_timeout"] = True
    except Exception as exc:
        result.update(status="infrastructure_error", error=f"{type(exc).__name__}: {exc}")
    finally:
        if adapter is not None:
            try:
                adapter.close()
            except Exception as exc:
                result.update(status="infrastructure_error", close_error=f"{type(exc).__name__}: {exc}")
    result["collection_seconds"] = time.perf_counter() - started
    valid = result["status"] in ("success", "fail", "timeout") and not result.get("error")
    result["valid_training_rollout"] = valid
    if not valid:
        result["discarded_transition_count"] = len(controller.transitions)
        result["terminal_reward"] = None
        return {"result": result, "transitions": []}
    reward = float(result["status"] == "success")
    result["terminal_reward"] = reward
    result["router_transitions"] = len(controller.transitions)
    for transition in controller.transitions:
        transition["return"] = reward
    return {"result": result, "transitions": controller.transitions}
