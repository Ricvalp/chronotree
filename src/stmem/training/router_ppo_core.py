"""Router-only PPO math and explicit RL checkpoints.

Each packet selection is a categorical action. Completed training episodes
provide the same undiscounted terminal success return to all their packet
actions. The frozen robot policy and proposal constructor are outside this
module; their outputs never become trainable through these losses.
"""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Categorical

from stmem.memory.utility_routing import build_scorer, feature_spec
from stmem.training.runtime import load_checkpoint
from stmem.training.utility_routers import load_utility_router, normalize_reader

SCHEMA = "utility_router_ppo_checkpoint_v1"
OBJECTIVE = "terminal_task_success"
DEFAULT_OPTIONS = {
    "gamma": 1.0, "temperature": .25, "clip_ratio": .2,
    "value_coef": .5, "entropy_coef": .001, "target_kl": .02,
    "lr": 3e-5, "epochs": 4, "batch": 256, "max_grad_norm": .5,
    "normalize_advantage": True, "critic_hidden": 128,
}


def resolve_options(options=None):
    options = {} if options is None else dict(options)
    if set(options) - set(DEFAULT_OPTIONS):
        raise ValueError(f"Unknown PPO options: {sorted(set(options) - set(DEFAULT_OPTIONS))}")
    result = {**DEFAULT_OPTIONS, **options}
    if result["gamma"] != 1.0:
        raise ValueError("This pilot uses complete-episode undiscounted terminal returns")
    for key in ("epochs", "batch", "critic_hidden"):
        if isinstance(result[key], bool) or not isinstance(result[key], int) or result[key] < 1:
            raise ValueError(f"PPO {key} must be a positive integer")
    for key in ("temperature", "clip_ratio", "target_kl", "lr", "max_grad_norm"):
        if isinstance(result[key], bool) or not math.isfinite(result[key]) or result[key] <= 0:
            raise ValueError(f"PPO {key} must be finite and positive")
    if result["clip_ratio"] >= 1:
        raise ValueError("PPO clipping ratio must be less than one")
    for key in ("value_coef", "entropy_coef"):
        if isinstance(result[key], bool) or not math.isfinite(result[key]) or result[key] < 0:
            raise ValueError(f"PPO {key} must be finite and nonnegative")
    if not isinstance(result["normalize_advantage"], bool):
        raise ValueError("PPO normalize_advantage must be boolean")
    return result


class PPOActorCritic(nn.Module):
    """Existing packet scorer plus a critic of the same observable query."""

    def __init__(self, actor, query_dim=None, hidden=128):
        super().__init__()
        spec = feature_spec(actor.width)
        self.query_dim = spec["query_dim"]
        self.candidate_dim = spec["candidate_dim"]
        if query_dim is not None and query_dim != self.query_dim:
            raise ValueError("PPO critic query differs from observable routing schema")
        if isinstance(hidden, bool) or not isinstance(hidden, int) or hidden < 1:
            raise ValueError("PPO critic hidden width must be positive")
        self.critic_hidden = hidden
        self.actor = actor.requires_grad_(True)
        self.critic = nn.Sequential(nn.Linear(self.query_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        # A known initial baseline; hidden layers can learn after the first update.
        nn.init.zeros_(self.critic[-1].weight)
        nn.init.zeros_(self.critic[-1].bias)
        self.eval()

    @property
    def device(self):
        return next(self.parameters()).device

    def train(self, mode=True):
        # Evaluation mode does not disable gradients. Avoid stochastic layers
        # changing behavior probabilities between rollout and PPO recomputation.
        return super().train(False)

    def distribution(self, query, candidates, mask, temperature=.25):
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Categorical temperature must be finite and positive")
        if (query.ndim != 2 or query.shape[-1] != self.query_dim or candidates.ndim != 3
                or candidates.shape[0] != len(query) or candidates.shape[-1] != self.candidate_dim
                or mask.shape != candidates.shape[:2] or mask.dtype != torch.bool
                or not len(query) or not mask.shape[1]):
            raise ValueError("PPO expects query[B,Q], candidates[B,K,D], bool mask[B,K]")
        if not mask.any(1).all():
            raise ValueError("Every routing action needs at least one feasible candidate")
        if not torch.isfinite(query).all() or not torch.isfinite(candidates[mask]).all():
            raise ValueError("PPO observable features must be finite")
        query = query.float()
        # Padding is not an observation; even NaN padding cannot affect scores
        # or gradients. One per-row query is broadcast to its candidate pool.
        candidates = torch.where(mask[..., None], candidates.float(), 0.)
        logits = self.actor(query[:, None].expand(-1, candidates.shape[1], -1), candidates)
        values = self.critic(query).squeeze(-1)
        if not torch.isfinite(logits[mask]).all() or not torch.isfinite(values).all():
            raise FloatingPointError("Nonfinite PPO scores or critic prediction")
        logits = (logits / temperature).masked_fill(~mask, -torch.inf)
        return Categorical(logits=logits), values


def initialize_actor_critic(initial_router_path, student_hash, reader, device="cpu"):
    actor, initial = load_utility_router(
        initial_router_path, device="cpu", expected_student_sha256=student_hash, expected_reader=reader,
    )
    return PPOActorCritic(actor).to(device), initial


def collate_transitions(rows, device="cpu"):
    """Pad observed candidate pools, preserving every action's original order."""
    if not rows:
        raise ValueError("PPO update has no routing transitions")
    queries = [torch.as_tensor(row["query"], dtype=torch.float32).detach().cpu() for row in rows]
    candidates = [torch.as_tensor(row["candidates"], dtype=torch.float32).detach().cpu() for row in rows]
    if (any(query.ndim != 1 for query in queries)
            or any(value.ndim != 2 or not len(value) for value in candidates)
            or len({query.shape for query in queries}) != 1
            or len({value.shape[-1] for value in candidates}) != 1):
        raise ValueError("Malformed observable query or candidate pool")
    width, length = candidates[0].shape[-1], max(map(len, candidates))
    values = torch.zeros(len(rows), length, width)
    mask = torch.zeros(len(rows), length, dtype=torch.bool)
    for index, value in enumerate(candidates):
        values[index, :len(value)] = value
        mask[index, :len(value)] = True
    actions = []
    for row, value in zip(rows, candidates):
        action = row["action"]
        if isinstance(action, bool) or not isinstance(action, int) or not 0 <= action < len(value):
            raise ValueError("Recorded PPO action is outside its original candidate pool")
        actions.append(action)
    result = {
        "query": torch.stack(queries), "candidates": values, "mask": mask,
        "actions": torch.tensor(actions, dtype=torch.long),
        "old_logp": torch.tensor([row["old_logp"] for row in rows], dtype=torch.float32),
        "old_values": torch.tensor([row["old_value"] for row in rows], dtype=torch.float32),
        "returns": torch.tensor([row["return"] for row in rows], dtype=torch.float32),
    }
    _validate_batch(result)
    return {key: value.to(device) for key, value in result.items()}


def _validate_batch(batch):
    keys = {"query", "candidates", "mask", "actions", "old_logp", "old_values", "returns"}
    if set(batch) != keys:
        raise ValueError("PPO batch requires only observable features and stored transition targets")
    size = len(batch["query"])
    if not size or any(batch[key].shape != (size,) for key in keys - {"query", "candidates", "mask"}):
        raise ValueError("PPO transition scalar fields have incorrect shape")
    mask, actions = batch["mask"], batch["actions"]
    if (mask.dtype != torch.bool or mask.ndim != 2 or len(mask) != size or not mask.any(1).all()
            or actions.dtype != torch.long or not ((actions >= 0) & (actions < mask.shape[1])).all()
            or not mask.gather(1, actions[:, None]).all()):
        raise ValueError("PPO action/mask is invalid")
    for key in ("old_logp", "old_values", "returns"):
        if not torch.isfinite(batch[key]).all():
            raise ValueError("Nonfinite rollout log probabilities, values or returns")
    if not ((batch["returns"] == 0) | (batch["returns"] == 1)).all():
        raise ValueError("PPO returns must be binary terminal success, with gamma=1")
    if (batch["old_logp"] > 1e-5).any():
        raise ValueError("Recorded categorical log probabilities cannot be positive")
    forced = mask.sum(1) == 1
    if forced.any() and (batch["old_logp"][forced].abs() > 1e-5).any():
        raise ValueError("Forced singleton actions must have log probability zero")


def clipped_policy_loss(new_logp, old_logp, advantages, clip_ratio=.2):
    """PPO-Clip for genuine categorical choices; singleton rows are excluded upstream."""
    ratio = (new_logp - old_logp).exp()
    if not torch.isfinite(ratio).all():
        raise FloatingPointError("Nonfinite PPO importance ratio")
    loss = -torch.minimum(ratio * advantages, ratio.clamp(1 - clip_ratio, 1 + clip_ratio) * advantages).mean()
    with torch.no_grad():
        log_ratio = new_logp - old_logp
        kl = ((ratio - 1) - log_ratio).mean()
        clipped = ((ratio - 1).abs() > clip_ratio).float().mean()
    return loss, kl, clipped


@torch.no_grad()
def behavior_logprob_error(model, batch, temperature=.25, batch_size=256):
    """Recheck the sealed behavior probabilities before any optimizer update.

    Candidate pools are the actual collected pools, not newly generated ones.
    This detects stale actor versions or precision/temperature mismatches without
    changing the actor, its gradients, or the stored rollout batch.
    """
    _validate_batch(batch)
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("Behavior verification batch size must be a positive integer")
    maximum = 0.
    with torch.autocast(device_type=model.device.type, enabled=False):
        for start in range(0, len(batch["query"]), batch_size):
            part = {key: value[start:start + batch_size].detach().to(model.device)
                    for key, value in batch.items()}
            distribution, _ = model.distribution(part["query"], part["candidates"], part["mask"], temperature)
            difference = (distribution.log_prob(part["actions"]) - part["old_logp"]).abs()
            if not torch.isfinite(difference).all():
                raise FloatingPointError("Nonfinite behavior log probability difference")
            maximum = max(maximum, float(difference.max()))
    return maximum


def update_ppo(model, optimizer, batch, options=None, generator=None):
    """Optimize one fixed, on-policy, complete-episode collection round."""
    options = resolve_options(options)
    _validate_batch(batch)
    if model.critic_hidden != options["critic_hidden"]:
        raise ValueError("PPO critic configuration differs from the actor-critic model")
    if generator is None or generator.device.type != "cpu":
        raise ValueError("PPO update requires an explicit CPU generator for reproducible minibatches")
    if any(group["lr"] != options["lr"] for group in optimizer.param_groups):
        raise ValueError("PPO optimizer learning rate differs from the fixed options")
    # Keep one immutable CPU rollout buffer; only bounded minibatches use GPU RAM.
    batch = {key: value.detach().cpu() for key, value in batch.items()}
    choice = batch["mask"].sum(1) > 1
    advantages = batch["returns"] - batch["old_values"]
    raw_choices = advantages[choice]
    advantage_metrics = {
        "return_mean": float(batch["returns"].mean()),
        "successful_transitions": int(batch["returns"].sum()),
        "choice_return_classes": int(batch["returns"][choice].unique().numel()),
        "raw_advantage_mean": float(raw_choices.mean()) if choice.any() else 0.,
        "raw_advantage_std": float(raw_choices.std(unbiased=False)) if choice.any() else 0.,
    }
    if options["normalize_advantage"] and choice.any():
        selected = advantages[choice]
        advantages[choice] = (selected - selected.mean()) / selected.std(unbiased=False).clamp_min(1e-8)
    advantage_metrics.update(
        policy_advantage_std=float(advantages[choice].std(unbiased=False)) if choice.any() else 0.,
        zero_policy_advantage=not bool(advantages[choice].ne(0).any()),
    )
    logs, updates, epochs_completed, stopped = [], 0, 0, False
    model.train()
    for _ in range(options["epochs"]):
        order = torch.randperm(len(choice), generator=generator)
        for ids in order.split(options["batch"]):
            part = {key: value[ids].to(model.device) for key, value in batch.items()}
            dist, values = model.distribution(part["query"], part["candidates"], part["mask"], options["temperature"])
            active = part["mask"].sum(1) > 1
            if active.any():
                actor_loss, kl, clip_fraction = clipped_policy_loss(
                    dist.log_prob(part["actions"])[active], part["old_logp"][active],
                    advantages[ids].to(model.device)[active], options["clip_ratio"],
                )
                entropy = dist.entropy()[active].mean()
            else:
                actor_loss = kl = clip_fraction = entropy = values.new_zeros(())
            # MSE, with the explicit value_coef=.5; no extra implicit half.
            value_loss = (values - part["returns"]).square().mean()
            row = {"actor_loss": float(actor_loss.detach()), "value_loss": float(value_loss.detach()),
                   "entropy": float(entropy.detach()), "approx_kl": float(kl),
                   "clip_fraction": float(clip_fraction), "minibatch_transitions": len(ids),
                   "minibatch_choices": int(active.sum())}
            if row["approx_kl"] > options["target_kl"]:
                logs.append({**row, "optimizer_update": False})
                stopped = True
                break
            loss = actor_loss + options["value_coef"] * value_loss - options["entropy_coef"] * entropy
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite PPO optimization loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), options["max_grad_norm"], error_if_nonfinite=True)
            optimizer.step()
            logs.append({**row, "optimizer_update": True, "gradient_norm_before_clip": float(norm)})
            updates += 1
        if stopped:
            break
        epochs_completed += 1
    optimized = [row for row in logs if row["optimizer_update"]]
    result = {
        **advantage_metrics,
        "transitions": len(choice), "choices": int(choice.sum()), "forced_transitions": int((~choice).sum()),
        "optimizer_updates": updates, "epochs_completed": epochs_completed, "early_stop_kl": stopped,
        "max_observed_kl": max((row["approx_kl"] for row in logs), default=0.),
    }
    for key in ("actor_loss", "value_loss", "entropy", "approx_kl", "clip_fraction", "gradient_norm_before_clip"):
        weight_key = "minibatch_choices" if key in ("actor_loss", "entropy", "approx_kl", "clip_fraction") else "minibatch_transitions"
        count = sum(row[weight_key] for row in optimized)
        result[key] = sum(row[key] * row[weight_key] for row in optimized) / count if count else 0.
    return result


def make_ppo_checkpoint(model, optimizer, initial_state, *, manifest_id, initial_router_sha256,
                        step, options=None, rng_state=None):
    options = resolve_options(options)
    if not manifest_id or not initial_router_sha256 or isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("PPO checkpoint needs manifest, initialization identity and a nonnegative round")
    identity = {key: deepcopy(initial_state["identity"][key]) for key in (
        "student_sha256", "teacher_sha256", "reader", "feature_spec", "protocol")}
    identity.update(schema=SCHEMA, ppo_manifest_id=manifest_id, initial_router_sha256=initial_router_sha256)
    return {
        "schema": SCHEMA, "stage": "router", "step": step, "step_semantics": "ppo_update_rounds",
        "model": deepcopy(model.actor.state_dict()), "critic": deepcopy(model.critic.state_dict()),
        "optimizer": deepcopy(optimizer.state_dict()) if optimizer is not None else None,
        "config": deepcopy(initial_state["config"]), "reader": normalize_reader(identity["reader"]).lower(),
        "identity": identity, "feature_schema": deepcopy(identity["feature_spec"]),
        "protocol": deepcopy(identity["protocol"]), "utility_protocol": deepcopy(identity["protocol"]),
        "ppo_manifest_id": manifest_id, "ppo_options": options, "rng_state": deepcopy(rng_state),
        "initialization": {"router_sha256": initial_router_sha256, "step": initial_state["step"],
                           "schema": initial_state["schema"], "identity": deepcopy(initial_state["identity"])},
        "provenance": {"objective": OBJECTIVE, "compact": identity["student_sha256"],
                       "teacher": identity["teacher_sha256"], "initial_router": initial_router_sha256,
                       "ppo_manifest_id": manifest_id, "training_split": "train",
                       "reward": "benchmark_terminal_success_only", "discount": 1.0},
    }


def load_ppo_router(path: str | Path, *, device="cpu", expected_student_sha256=None,
                    expected_teacher_sha256=None, expected_reader=None):
    """Load only explicitly identified success-trained routers, frozen for rollout."""
    state = load_checkpoint(path)
    if (state.get("schema") != SCHEMA or state.get("stage") != "router"
            or state.get("step_semantics") != "ppo_update_rounds"):
        raise ValueError("Not an explicit router PPO checkpoint")
    identity, provenance = state["identity"], state["provenance"]
    if identity.get("schema") != SCHEMA or not state.get("ppo_manifest_id"):
        raise ValueError("PPO checkpoint lacks its scientific identity")
    if (provenance.get("objective") != OBJECTIVE or provenance.get("training_split") != "train"
            or provenance.get("reward") != "benchmark_terminal_success_only" or provenance.get("discount") != 1.0):
        raise ValueError("PPO checkpoint objective/split/reward provenance differs")
    for expected, key, recorded in (
        (expected_student_sha256, "student_sha256", provenance.get("compact")),
        (expected_teacher_sha256, "teacher_sha256", provenance.get("teacher")),
    ):
        if recorded != identity[key] or (expected is not None and expected != identity[key]):
            raise ValueError(f"PPO checkpoint {key} differs from its frozen policy")
    reader = normalize_reader(identity["reader"])
    if (normalize_reader(state["reader"]) != reader
            or normalize_reader(state["config"]["reader"]) != reader
            or (expected_reader is not None and normalize_reader(expected_reader) != reader)):
        raise ValueError("PPO router reader differs from deployment")
    if (state["ppo_manifest_id"] != identity.get("ppo_manifest_id")
            or state["ppo_manifest_id"] != provenance.get("ppo_manifest_id")
            or identity.get("initial_router_sha256") != provenance.get("initial_router")
            or identity.get("initial_router_sha256") != state["initialization"].get("router_sha256")):
        raise ValueError("PPO checkpoint initialization or manifest identity differs")
    spec = feature_spec(int(state["config"]["model"]["width"]))
    if state["feature_schema"] != spec or identity["feature_spec"] != spec:
        raise ValueError("PPO observable feature schema differs")
    if (state["protocol"] != identity["protocol"] or state["utility_protocol"] != identity["protocol"]
            or state["initialization"]["identity"]["protocol"] != identity["protocol"]):
        raise ValueError("PPO packet protocol changed")
    for key in ("student_sha256", "teacher_sha256", "reader", "feature_spec"):
        if state["initialization"]["identity"].get(key) != identity[key]:
            raise ValueError("PPO initialization refers to a different policy/feature schema")
    resolve_options(state["ppo_options"])
    actor = build_scorer(spec["width"], key_width=int(state["protocol"].get("key_width", 128)))
    actor.load_state_dict(state["model"], strict=True)
    if any(not torch.isfinite(parameter).all() for parameter in actor.parameters()):
        raise ValueError("Nonfinite PPO actor weights")
    actor.to(device).eval().requires_grad_(False)
    return actor, state
