"""Training-only forward path for context tensors assembled by CPU workers.

The encoders, token schema, adapter and decoder are unchanged. This wrapper is
inside DDP so gradients through the shared adapter/clock/decoder are synchronized;
checkpoints still serialize the underlying MemoryPolicy, without wrapper prefixes.
"""

from __future__ import annotations

import torch
from torch import nn

from stmem.models.action_flow import flow_sample, masked_mse
from stmem.models.batched_policy import TokenBank


def _to_device(bank, device):
    return TokenBank(*(value.to(device, non_blocking=True) for value in (
        bank.content, bank.metadata, bank.valid, bank.log_count,
    )))


def _gather_context(context, bias, current_width, owners, rows):
    """Keep the current/goal/clock prefix and gather one history frontier per owner."""
    history = context[owners[:, None], current_width + rows]
    weights = bias[owners[:, None], current_width + rows].masked_fill(rows < 0, -torch.inf)
    return (
        torch.cat((context[owners, :current_width], history), dim=1),
        torch.cat((bias[owners, :current_width], weights), dim=1),
    )


class CachedPolicyForward(nn.Module):
    """Decode worker-packed contexts, optionally selecting a random TREE proposal during fitting."""

    def __init__(self, policy):
        super().__init__()
        self.policy = policy
        if not policy.encoders_frozen or not policy.history_enabled:
            raise ValueError("Cached compact training requires frozen full-history encoders")

    def context(self, batch):
        policy = self.policy
        device = policy.device
        current = _to_device(batch.current, device)
        history = _to_device(batch.history, device)
        clocks = batch.clocks.to(device, non_blocking=True)
        text = batch.text.to(device, non_blocking=True)
        size = len(batch.positions)
        pieces = [current.adapt(policy.adapter)]
        if policy.current_state_enabled:
            states = batch.current_state.to(device, non_blocking=True).float()
            pieces.append(policy.encode_current_state(states)[:, None])
        pieces.extend([text[:, None], policy.clock(clocks / 100)[:, None]])
        current_tokens = torch.cat(pieces, dim=1)
        current_valid = torch.cat([
            current.valid,
            torch.ones(size, 2 + int(policy.current_state_enabled), device=device, dtype=torch.bool),
        ], dim=1)
        history_tokens = history.adapt(policy.adapter)
        history_bias = history.log_count if policy.config["model"].get("mass_bias", True) else (
            torch.zeros_like(history.log_count)
        )
        history_bias = history_bias.masked_fill(~history.valid, -torch.inf)
        current_bias = torch.zeros_like(current_valid, dtype=torch.float32).masked_fill(
            ~current_valid, -torch.inf
        )
        stats = {
            "history_leaves": batch.history_leaf_counts.to(device, non_blocking=True),
            "history_context_tokens": history.valid.sum(dim=1),
            "current_visual_tokens": current.valid.sum(dim=1),
        }
        return (
            torch.cat([current_tokens, history_tokens], dim=1),
            torch.cat([current_bias, history_bias], dim=1),
            stats,
        )

    @torch.no_grad()
    def _choose_refinement(self, batch, context, bias, current_width):
        counts = batch.refinement_counts
        size = len(batch.positions)
        if len(counts) != size or min(counts) < 1:
            raise ValueError("Every training decision needs at least one complete TREE frontier")
        device = context.device
        rows = batch.refinement_rows.to(device, non_blocking=True)
        if max(counts) == 1:
            return rows, context.new_zeros(size, dtype=torch.float32)

        # An independent probe draw is shared across all alternatives for a
        # decision. Only the ordinary optimization draw receives a gradient.
        from stmem.training.utility_study import paired_flow_randomness

        noise, probe_time = paired_flow_randomness(
            batch.target_chunk, batch.positions, self.policy.config["seed"] + (1 << 32),
        )
        valid = batch.target_valid.to(device, non_blocking=True)
        noisy, probe_time, target, _ = flow_sample(
            batch.target_chunk.to(device, non_blocking=True), valid, self.policy.normalizer,
            noise=noise.to(device), time=probe_time.to(device),
        )
        # Only ambiguous decisions need decoder probes. Chunk those probes at
        # the training microbatch size to bound transient GPU memory even at K=8.
        ids, owners, slots, starts = [], [], [], []
        cursor = 0
        for owner, count in enumerate(counts):
            starts.append(cursor)
            if count > 1:
                ids.extend(range(cursor, cursor + count))
                owners.extend([owner] * count)
                slots.extend(range(count))
            cursor += count
        ids, owners, slots = (torch.tensor(values, device=device) for values in (ids, owners, slots))
        scores = torch.full((size, max(counts)), torch.inf, device=device)
        # Avoid caching detached low-precision decoder parameters in the
        # surrounding training autocast scope during these no-grad forwards.
        with torch.autocast(device.type, enabled=torch.is_autocast_enabled(device.type),
                            dtype=torch.get_autocast_dtype(device.type), cache_enabled=False):
            for block in range(0, len(ids), size):
                ix = slice(block, block + size)
                group = owners[ix]
                tokens, weights = _gather_context(context, bias, current_width, group, rows[ids[ix]])
                prediction = self.policy.decoder(noisy[group], probe_time[group], tokens, weights)
                scores[group, slots[ix]] = masked_mse(prediction, target[group], valid[group], reduction="none")
        counts_t = torch.tensor(counts, device=device)
        scores[:, 0].masked_fill_(counts_t == 1, 0)
        legal = torch.arange(max(counts), device=device)[None] < counts_t[:, None]
        if not torch.isfinite(scores.masked_fill(~legal, 0)).all():
            raise FloatingPointError("Nonfinite TREE refinement discovery loss")
        minimum, winner = scores.min(dim=1)
        advantage = scores.masked_fill(~legal, 0).sum(dim=1) / counts_t - minimum
        return rows[torch.tensor(starts, device=device) + winner], advantage

    def forward(self, batch, noisy_action, time, *, progress=None):
        if progress is not None:
            progress.update("cached_context_transfer")
        context, bias, stats = self.context(batch)
        if getattr(batch, "refinement_rows", None) is not None:
            current_width = context.shape[1] - batch.history.valid.shape[1]
            rows, advantage = self._choose_refinement(batch, context, bias, current_width)
            owners = torch.arange(len(batch.positions), device=context.device)
            context, bias = _gather_context(context, bias, current_width, owners, rows)
            stats["history_context_tokens"] = (rows >= 0).sum(dim=1)
            stats["refinement_candidates"] = torch.tensor(batch.refinement_counts, device=context.device)
            stats["refinement_loss_advantage"] = advantage
        if progress is not None:
            progress.update("forward")
        return self.policy.decoder(noisy_action, time, context, bias), stats
