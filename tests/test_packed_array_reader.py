"""Synthetic, bit-for-bit parity of mapped rows with the causal HDF5 reader."""

from dataclasses import fields
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from test_hierarchy_cache import leaf_cache, refresh_leaf_manifest  # noqa: F401 -- pytest fixture
from stmem.data.cache import episode_key
from stmem.data.hierarchy_cache import build_hierarchy_cache
from stmem.training import packed_context
from stmem.training.packed_context import PackedContextReader


@pytest.fixture
def sources(leaf_cache, tmp_path):  # noqa: F811
    from stmem.data.packed_arrays import build_packed_arrays

    # One episode has no conditioning and no execution at its first decision.
    # The other retains both sources, completed blocks and partial prefixes.
    with h5py.File(leaf_cache / "TaskA.h5", "r+") as src:
        conditioning = src[episode_key("TaskA", "episode_1")]["conditioning"]
        for key in list(conditioning):
            del conditioning[key]
    refresh_leaf_manifest(leaf_cache, "TaskA")
    hierarchy = build_hierarchy_cache(leaf_cache)
    arrays = tmp_path / "arrays"
    build_packed_arrays(leaf_cache, hierarchy, output_root=arrays)
    return leaf_cache, hierarchy, arrays


def assert_context_equal(left, right):
    assert left.leaf_count == right.leaf_count
    assert left.study_context == right.study_context
    assert len(left.refinement_rows) == len(right.refinement_rows)
    for a, b in zip(left.refinement_rows, right.refinement_rows):
        assert torch.equal(a, b)
    assert torch.equal(left.text, right.text)
    for name in ("current", "history"):
        for field in fields(left.history):
            a, b = [getattr(getattr(ctx, name), field.name) for ctx in (left, right)]
            assert a.dtype == b.dtype and torch.equal(a, b)
    if left.debug:
        assert left.debug.keys() == right.debug.keys()
        for key in ("method", "budget", "roots", "selected_nodes", "leaves"):
            np.testing.assert_array_equal(left.debug[key], right.debug[key])
        assert left.debug["columns"].keys() == right.debug["columns"].keys()
        for key, a in left.debug["columns"].items():
            np.testing.assert_array_equal(a, right.debug["columns"][key])


def test_mapped_selection_matches_reference_including_ties_and_prefixes(sources, monkeypatch):
    leaf, hierarchy, arrays = sources
    cfg = {"seed": 17, "model": {"width": 4, "block_size": 2, "budgets": [12]},
           "training": {"intermediate_probability": 0.0, "tree_refinement_candidates": 4}}
    reference = PackedContextReader(cfg, leaf, hierarchy)
    mapped = PackedContextReader(cfg, leaf, hierarchy, packed_arrays_root=arrays, maximum_indices=1)
    original_context = packed_context.context_family

    def constant_priority(*args):
        kind, budget, _ = original_context(*args)
        return kind, budget, SimpleNamespace(random=lambda: .5)

    covered = set()
    try:
        for tied in (False, True):
            if tied:
                # Exercise ID tie breaks, including equal scores at the FLAT cutoff.
                monkeypatch.setattr(packed_context, "context_family", constant_priority)
            for kind in ("tree", "flat", "uniform", "current"):
                cfg["training"]["context_mix"] = {kind: 1.0}
                for position, (episode, step) in enumerate((
                    ("episode_1", 0), ("episode_0", 0), ("episode_0", 2),
                    ("episode_0", 4), ("episode_1", 6), ("episode_0", 8),
                )):
                    info = SimpleNamespace(task="TaskA", episode_id=episode, index=step,
                                           execution_history_frames=step // 2)
                    decision = SimpleNamespace(info=info, clocks=(4., float(step)))
                    for debug in (False, True):
                        before = reference.prepare(decision, position, debug=debug)
                        after = mapped.prepare(decision, position, debug=debug)
                        assert_context_equal(before, after)
                    if kind == "flat":
                        covered.add(before.leaf_count)
                        assert sum(after.debug["columns"]["count"]) == after.leaf_count
        assert 0 in covered and max(covered) > max(cfg["model"]["budgets"])
    finally:
        mapped.close()
        reference.close()


def test_mapped_training_reads_no_hdf5_node_fields(sources, monkeypatch):
    leaf, hierarchy, arrays = sources
    cfg = {"seed": 17, "model": {"width": 4, "block_size": 2, "budgets": [12]},
           "training": {"intermediate_probability": 0.0}}
    mapped = PackedContextReader(cfg, leaf, hierarchy, packed_arrays_root=arrays)
    original_read = mapped._read

    def inspect(dataset, rows=None):
        assert "/nodes/" not in dataset.name
        return original_read(dataset, rows)

    monkeypatch.setattr(mapped, "_read", inspect)
    info = SimpleNamespace(task="TaskA", episode_id="episode_0", index=6, execution_history_frames=3)
    decision = SimpleNamespace(info=info, clocks=(4., 6.))
    try:
        for kind in ("flat", "tree"):
            cfg["training"]["context_mix"] = {kind: 1.0}
            mapped.prepare(decision, 1)
    finally:
        mapped.close()
