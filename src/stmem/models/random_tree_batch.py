"""Differentiable random TREE and FLAT reads from freshly encoded visual evidence.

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

from stmem.memory.hierarchy import stable_id
from stmem.models.batched_policy import TokenBank
from stmem.training.packed_context import context_family, flat_promotion_mask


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


@dataclass(frozen=True)
class TreeCut:
    positions: tuple
    frontiers: tuple
    history_width: int
    source_rows: torch.Tensor
    counts: torch.Tensor
    depths: torch.Tensor
    scales: torch.Tensor
    flat: bool


def _flat_cut(cfg, info, position, valid, tokens, block_size):
    """Return row indices and segment sizes in the serial FLAT reader's order."""
    conditioning_blocks = (len(info.conditioning) + block_size - 1) // block_size
    full_execution_blocks, pending = divmod(len(info.execution_prefix), block_size)
    complete_end = conditioning_blocks + full_execution_blocks
    occupied = valid.reshape(-1, tokens).any(axis=1)
    # Each source-local binary counter has one root per set bit in its
    # nonempty block count. The current execution prefix is a separate root.
    root_count = (int(occupied[:conditioning_blocks].sum()).bit_count()
                  + int(occupied[conditioning_blocks:complete_end].sum()).bit_count()
                  + int(bool(pending) and occupied[complete_end]))
    _, budget, rng = context_family(cfg, position, root_count)
    rows = np.flatnonzero(valid)
    # Only the visual modality is enabled here. The two possible FLAT groups
    # occur in archive order: conditioning followed by execution.
    source = rows >= conditioning_blocks * tokens
    groups, codes = np.unique(source, return_inverse=True)

    def leaf_id(index):
        # Stable IDs are only required for exact ties between random scores.
        block, slot = divmod(int(rows[index]), tokens)
        if block < conditioning_blocks:
            frames, source = info.conditioning, "conditioning"
        else:
            block -= conditioning_blocks
            frames, source = info.execution_prefix, "execution"
        frames = frames[block * block_size : (block + 1) * block_size]
        completed = source == "conditioning" or len(frames) == block_size
        prefix = source + (":complete" if completed else ":prefix")
        return f"{stable_id(prefix, (f.event_id for f in frames))}:visual:{slot}"

    selected = flat_promotion_mask(codes, len(groups), budget, rng, leaf_id)
    explicit = rows[selected]
    segments = [rows[(codes == group) & ~selected] for group in range(len(groups))]
    sizes = [1] * len(explicit) + [len(segment) for segment in segments if len(segment)]
    return np.concatenate([explicit, *segments]), sizes


def _plan_cut(cfg, packed, positions, geometry):
    if len(positions) != len(packed.metadata):
        raise ValueError("Live compact history needs one sampler position per decision")
    families = {name.upper() for name, weight in cfg["training"]["context_mix"].items() if weight}
    if families not in ({"TREE"}, {"FLAT"}):
        raise ValueError("Live compact history requires exclusively random TREE or FLAT")
    flat = families == {"FLAT"}
    tokens = cfg["model"]["visual_tokens"]
    block_size = packed.block_size
    quotas = [tokens // block_size + int(i < tokens % block_size) for i in range(block_size)]
    slot_names = np.asarray(list(map(str, range(tokens))))
    frontiers = []
    sources, lengths, depths, scales = [], [], [], []
    for owner, (info, position) in enumerate(zip(packed.metadata, positions)):
        if flat:
            rows, counts = _flat_cut(cfg, info, position, geometry[owner, :, 3], tokens, block_size)
            sources.append(rows + owner * geometry.shape[1])
            frontiers.append(len(counts))
            lengths.extend(counts)
            depths.extend(int(count > 1) for count in counts)
            scales.extend([0] * len(counts))
            continue
        anchors = geometry[owner, :, :3].astype(np.float64)
        roots = _roots(info, geometry[owner, :, 3], tokens, block_size)
        _, budget, rng = context_family(cfg, position, len(roots))
        # Use the encoder's FP32 center clocks, including their tie semantics.
        blocks = packed.history.owner == owner
        times = np.repeat(packed.history.times[blocks].numpy(), quotas, axis=1).reshape(-1)
        nodes = _random_cut(roots, budget, rng, anchors, times, slot_names)
        frontiers.append(len(nodes))
        for node in nodes:
            sources.append(node.leaves + owner * geometry.shape[1])
            lengths.append(len(node.leaves))
            depths.append(node.depth)
            scales.append(node.scale)
    rows = np.concatenate(sources) if sources else np.empty(0, dtype=np.int64)
    return TreeCut(tuple(positions), tuple(frontiers), geometry.shape[1], torch.from_numpy(rows),
                   torch.tensor(lengths, dtype=torch.long), torch.tensor(depths, dtype=torch.float32),
                   torch.tensor(scales, dtype=torch.float32), flat)


def prepare_tree_cut(cfg, packed, positions):
    """Build the exact cut from preselected observed center points in the CPU loader.

    Every valid center has itself as a finite zero-distance neighbor, so its slot
    is valid in forward_batched. Both paths use the same original FP32 XYZ and
    source-local clock. The queue retains one index per real leaf plus three
    scalars per selected node. No descriptor or trainable value enters the cut.
    """
    if cfg["model"].get("encoder_options", {}).get("center_sampling") is None:
        return None  # The legacy FPS selector runs inside the encoder.
    blocks = packed.history
    tokens = cfg["model"]["visual_tokens"]
    width = max(blocks.blocks_per_example) * tokens
    geometry = np.zeros((len(packed.metadata), width, 4), dtype=np.float32)
    point_count = blocks.points.shape[-2]
    if len(blocks.owner) and point_count:
        points, valid = blocks.points.numpy(), blocks.valid.numpy()
        block_ids = np.arange(len(blocks.owner))[:, None]
        owners, offsets = blocks.owner.numpy()[:, None], blocks.slot.numpy()[:, None] * tokens
        times = blocks.times.numpy()
        for frame in range(packed.block_size):
            quota = tokens // packed.block_size + int(frame < tokens % packed.block_size)
            supplied = blocks.center_indices[quota][:, frame].numpy()
            indices = np.clip(supplied, 0, point_count - 1)
            centers = points[block_ids, frame, indices]
            occupied = ((supplied >= 0) & (supplied < point_count) & valid[block_ids, frame, indices]
                        & np.isfinite(centers).all(axis=-1) & np.isfinite(times[:, frame, None]))
            slots = offsets + np.arange(quota)
            geometry[owners, slots, :3] = centers[..., :3]
            geometry[owners, slots, 3] = occupied
            offsets = offsets + quota
    return _plan_cut(cfg, packed, positions, geometry)


def random_tree_bank(policy, history, packed, positions):
    """Reduce whole frontiers on-device with gradients to every encoded leaf."""
    if policy.encoder.history_events_enabled:
        raise ValueError("Live compact training requires the visual-only historical tokenizer")
    if not history.valid.shape[1]:
        return history
    cut = packed.tree_cut
    if cut is None:
        geometry = torch.cat((history.metadata[..., :3], history.valid[..., None]), dim=-1)
        cut = _plan_cut(policy.config, packed, positions, geometry.detach().cpu().numpy())
    if cut.positions != tuple(positions) or cut.history_width != history.valid.shape[1]:
        raise ValueError("Prepared history cut does not match the sampled minibatch")
    if not len(cut.source_rows):
        return TokenBank(history.content[:, :0], history.metadata[:, :0], history.valid[:, :0], history.log_count[:, :0])

    device = history.content.device
    source_rows = cut.source_rows.to(device)
    counts = cut.counts.to(device)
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
    if cut.flat:
        # FLAT pools all unselected leaves of a source into one disconnected
        # residual, which may contain both completed blocks and a pending one.
        flags = torch.cat((reduce(metadata[:, 16:17], "min"), (counts > 1)[:, None], flags[:, 2:]), dim=1)
    log_count = counts.float().log()
    stats = torch.stack((log_count, cut.depths.to(device) / 16, cut.scales.to(device).log1p()), dim=1)
    meta = torch.cat((anchors, lower[:, :3], upper[:, :3], lower[:, 3:4], upper[:, 3:5],
                      lower[:, 4:5], stats, flags, (counts == 1)[:, None]), dim=1)

    def pad(values):
        return pad_sequence(values.split(cut.frontiers), batch_first=True)

    return TokenBank(pad(content), pad(meta), pad(torch.ones_like(counts, dtype=torch.bool)), pad(log_count))
