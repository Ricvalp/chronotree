"""Differentiable random TREE reads from freshly encoded visual evidence.

Selection uses detached observed geometry and frame identities. Only the chosen
frontier is materialized: every valid leaf contributes to one FP32 reduction
whose gradient flows back through the visual encoder.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import itertools

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from stmem.models.batched_policy import TokenBank
from stmem.training.packed_context import context_family


@dataclass(eq=False)
class _Region:
    leaves: np.ndarray
    depth: int
    scale: int = 0
    children: tuple = ()


def _local(rows):
    # A balanced median split has height ceil(log2(n)), even for partial blocks.
    return _Region(rows, (len(rows) - 1).bit_length())


def _roots(info, valid, tokens, block_size):
    """Match the two source-local binary counters, keeping the pending prefix separate."""
    slot = 0
    roots = []
    for frames, conditioning in ((info.conditioning, True), (info.execution_prefix, False)):
        forest = []
        for start in range(0, len(frames), block_size):
            offset = slot * tokens
            rows = np.flatnonzero(valid[offset:offset + tokens]) + offset
            slot += 1
            if not rows.size:
                continue
            root = _local(rows)
            completed = conditioning or start + block_size <= len(frames)
            if completed:
                while forest and forest[-1].scale == root.scale:
                    left = forest.pop()
                    root = _Region(
                        np.concatenate((left.leaves, root.leaves)),
                        1 + max(left.depth, root.depth), root.scale + 1, (left, root),
                    )
            forest.append(root)
        roots.extend(forest)
    return roots


def _random_cut(roots, budget, rng, anchors, times, slot_names):
    """Assign one random priority per splittable node when it becomes visible."""
    active = dict.fromkeys(roots)
    queue = []
    serial = itertools.count()

    def enqueue(nodes):
        for node in nodes:
            if len(node.leaves) > 1:
                heapq.heappush(queue, (-rng.random(), next(serial), node))

    if len(active) < budget:
        enqueue(roots)
    while len(active) < budget and queue:
        _, _, node = heapq.heappop(queue)
        if node.children:
            children = node.children
        else:
            rows = node.leaves
            xyz = anchors[rows]
            axis = int(np.argmax(np.ptp(xyz, axis=0)))
            # Within a local block, each visual stable ID ends with its decimal slot.
            slots = rows % len(slot_names)
            order = np.lexsort((slot_names[slots], times[rows], xyz[:, axis]))
            ranked = rows[order]
            middle = len(ranked) // 2
            children = (_local(ranked[:middle]), _local(ranked[middle:]))
        del active[node]
        active.update(dict.fromkeys(children))
        if len(active) < budget:
            enqueue(children)
    return list(active)


def random_tree_bank(policy, history, packed, positions):
    """Reduce an entire minibatch of exact-cover frontiers on the encoder device."""
    if policy.encoder.history_events_enabled:
        raise ValueError("Scratch TREE training requires the visual-only historical tokenizer")
    if len(positions) != len(packed.metadata):
        raise ValueError("Scratch TREE needs one sampler position per decision")
    if not history.valid.shape[1]:
        return history
    tokens = policy.encoder.visual_tokens
    block_size = policy.encoder.block_size
    quotas = [tokens // block_size + int(i < tokens % block_size) for i in range(block_size)]
    slot_names = np.asarray(list(map(str, range(tokens))))
    # One small device-to-CPU copy for geometry and occupancy. Never transfer
    # latent features or create a Python tensor object per fine record.
    geometry = torch.cat((history.metadata[..., :3], history.valid[..., None]), dim=-1).detach().cpu().numpy()
    frontiers = []
    sources, lengths, depths, scales = [], [], [], []
    for owner, (info, position) in enumerate(zip(packed.metadata, positions)):
        anchors = geometry[owner, :, :3].astype(np.float64)
        roots = _roots(info, geometry[owner, :, 3], tokens, block_size)
        method, budget, rng = context_family(policy.config, position, len(roots))
        if method != "TREE":
            raise ValueError("Scratch TREE training requires tree-only context selection")
        # Use the encoder's FP32 center clocks, including their tie semantics.
        blocks = packed.history.owner == owner
        times = np.repeat(packed.history.times[blocks].numpy(), quotas, axis=1).reshape(-1)
        nodes = _random_cut(roots, budget, rng, anchors, times, slot_names)
        frontiers.append(len(nodes))
        for node in nodes:
            sources.append(node.leaves + owner * history.valid.shape[1])
            lengths.append(len(node.leaves))
            depths.append(node.depth)
            scales.append(node.scale)
    if not sources:
        return TokenBank(history.content[:, :0], history.metadata[:, :0], history.valid[:, :0], history.log_count[:, :0])

    device = history.content.device
    source_rows = torch.from_numpy(np.concatenate(sources)).to(device)
    counts = torch.tensor(lengths, device=device)
    features = history.content.flatten(0, 1).index_select(0, source_rows).float()
    metadata = history.metadata.flatten(0, 1).index_select(0, source_rows).float()

    def reduce(values, operation):
        return torch.segment_reduce(values.contiguous(), operation, lengths=counts, unsafe=True)

    content = reduce(features, "sum") / counts[:, None]
    anchors = reduce(metadata[:, :3], "mean")
    # Earlier minimum time means larger maximum age under the source-local clock.
    lower = reduce(metadata[:, [3, 4, 5, 9, 12]], "min")
    upper = reduce(metadata[:, [6, 7, 8, 10, 11]], "max")
    flags = metadata.index_select(0, counts.cumsum(0) - counts)[:, 16:22]
    log_count = counts.float().log()
    stats = torch.stack((log_count, torch.tensor(depths, device=device) / 16,
                         torch.tensor(scales, device=device).float().log1p()), dim=1)
    meta = torch.cat((anchors, lower[:, :3], upper[:, :3], lower[:, 3:4], upper[:, 3:5],
                      lower[:, 4:5], stats, flags, (counts == 1)[:, None]), dim=1)

    def pad(values):
        return pad_sequence(values.split(frontiers), batch_first=True)

    return TokenBank(pad(content), pad(meta), pad(torch.ones_like(counts, dtype=torch.bool)), pad(log_count))
