"""Synthetic diagnostics for the lossless frozen node sidecar and its publication."""
from pathlib import Path

import h5py
import numpy as np
import pytest

from test_hierarchy_cache import leaf_cache  # noqa: F401 -- pytest fixture
from stmem.data import packed_arrays as pa
from stmem.data.hierarchy_cache import build_hierarchy_cache
from stmem.training.checkpoints import file_sha256


def test_synthetic_build_coverage_estimate_and_read_parity(leaf_cache):  # noqa: F811
    hierarchy = build_hierarchy_cache(leaf_cache)
    inputs = [p for d in (leaf_cache, hierarchy) for p in d.glob("*.h5")]
    immutable = [file_sha256(p) for p in inputs]
    sizes = pa.estimate_packed_arrays(leaf_cache, hierarchy)["binary_bytes_by_task"]
    root = pa.build_packed_arrays(leaf_cache, hierarchy, task_index=1)
    assert pa.packed_array_status(leaf_cache, hierarchy, root)["missing_tasks"] == ["TaskA"]
    assert not (root / "manifest.json").exists()
    with pytest.raises(FileNotFoundError):
        pa.PackedArrayStore(root, leaf_root=leaf_cache, hierarchy_root=hierarchy)
    pa.build_packed_arrays(leaf_cache, hierarchy, task_index=0)
    manifest = pa.validate_packed_arrays(leaf_cache, hierarchy, full_hash=True)
    assert manifest["tasks"] == ["TaskA", "TaskB"]
    for task in manifest["tasks"]:
        assert sizes[task] == (root / task / "nodes.bin").stat().st_size
    store = pa.PackedArrayStore(root, leaf_root=leaf_cache, hierarchy_root=hierarchy)
    with h5py.File(hierarchy / "TaskA.h5", "r") as original:
        for key in original:
            cols = store.episode("TaskA", key)
            assert set(cols) == set(original[key]["nodes"]) - {"max_content"}
            for field, column in cols.items():
                reference = original[key]["nodes"][field]
                indices = np.array([3, 0, 3, 1, 2])
                if field in ("node_id", *pa.CATEGORIES):
                    np.testing.assert_array_equal(column[indices], reference.asstr()[:][indices])
                    assert column[1] == reference.asstr()[1]
                else:
                    np.testing.assert_array_equal(column[indices], reference[:][indices])
                    assert not column.flags.writeable
            blocks = original[key]["blocks"]
            for entry in original[key]["decisions"].values():
                nfull, prefix = entry.attrs["nfull"], entry.attrs["prefix_key"]
                used = list(sorted(blocks["conditioning"].values(), key=lambda b: int(Path(b.name).name)))
                used.extend(sorted(blocks["execution"].values(), key=lambda b: int(Path(b.name).name))[:nfull])
                if prefix:
                    used.append(blocks["prefix"][prefix])
                expected = np.concatenate([np.arange(b.attrs["leaf_count"]) + b.attrs["leaf_start"] for b in used])
                np.testing.assert_array_equal(store.active_leaves("TaskA", key, nfull, prefix), expected)
    store.close()
    assert [file_sha256(p) for p in inputs] == immutable
    old = (root / "TaskB" / "nodes.bin").stat().st_mtime_ns
    pa.build_packed_arrays(leaf_cache, hierarchy, task_index=1)
    assert (root / "TaskB" / "nodes.bin").stat().st_mtime_ns == old


def test_missing_or_changed_sources_rejected_before_publication(leaf_cache):  # noqa: F811
    hierarchy = build_hierarchy_cache(leaf_cache)
    path = leaf_cache / "TaskA.h5"
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 0x04
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="Changed immutable source"):
        pa.build_packed_arrays(leaf_cache, hierarchy, task_index=0)
    path.unlink()
    with pytest.raises(ValueError, match="leaf source"):
        pa.build_packed_arrays(leaf_cache, hierarchy)
    assert not pa.packed_array_status(leaf_cache, hierarchy)["completed_tasks"]


def test_packed_validation_detects_stale_binding_and_corruption(leaf_cache, tmp_path):  # noqa: F811
    hierarchy = build_hierarchy_cache(leaf_cache)
    root = pa.build_packed_arrays(leaf_cache, hierarchy)
    with pytest.raises(ValueError, match="incompatible"):
        pa.PackedArrayStore(root, leaf_root=hierarchy, hierarchy_root=hierarchy)
    path = root / "TaskB" / "nodes.bin"
    with path.open("r+b") as output:
        output.seek(-1, 2)
        output.write(b"\xff")
    with pytest.raises(ValueError, match="corrupt"):
        pa.validate_packed_arrays(leaf_cache, hierarchy, full_hash=True)
    with pytest.raises(ValueError, match="corrupt"):
        pa.build_packed_arrays(leaf_cache, hierarchy, task_index=1)
    layout = root / "TaskA" / "layout.json"
    layout.write_text(layout.read_text() + "\n")
    with pytest.raises(ValueError, match="corrupt"):
        pa.validate_packed_arrays(leaf_cache, hierarchy)


def test_partial_episode_restart_and_rejection_of_corrupt_committed_bytes(leaf_cache, monkeypatch):  # noqa: F811
    hierarchy = build_hierarchy_cache(leaf_cache)
    root = pa.default_packed_root(leaf_cache, hierarchy)
    original = pa._write_episode
    calls = []

    def interrupted(stream, episode, specs, check_stop, hasher):
        calls.append(episode.name)
        if len(calls) == 2:
            stream.write(b"incomplete last episode")
            raise pa._Interrupted
        return original(stream, episode, specs, check_stop, hasher)

    monkeypatch.setattr(pa, "_write_episode", interrupted)
    with pytest.raises(pa._Interrupted):
        pa.build_packed_arrays(leaf_cache, hierarchy, task_index=0)
    assert not (root / "TaskA").exists()
    data = root / ".TaskA.partial/nodes.bin"
    with data.open("r+b") as output:
        output.write(b"X")
    with pytest.raises(ValueError, match="Corrupted committed"):
        pa.build_packed_arrays(leaf_cache, hierarchy, task_index=0)
    with data.open("r+b") as output:
        output.write(pa.MAGIC)
    pa.build_packed_arrays(leaf_cache, hierarchy, task_index=0)
    assert calls == [calls[0], calls[1], calls[1]]
    assert (root / "TaskA/complete.json").exists()
    assert not (root / ".TaskA.partial").exists()


def test_utf8_ids_empty_columns_and_categories(tmp_path):
    p = tmp_path / "ids.h5"
    with h5py.File(p, "w") as file:
        labels = ["α", "longer-講", "a"]
        ids = file.create_dataset("ids", data=labels, dtype=h5py.string_dtype("utf-8"))
        assert pa._id_width(ids) == len(labels[1].encode())
        node_ids = pa._StringColumn(np.asarray(ids[:], dtype=f"S{pa._id_width(ids)}"))
        assert list(np.asarray(node_ids)) == labels
        assert node_ids[np.array([], dtype=int)].tolist() == []
        assert pa._id_width(file.create_dataset("empty", shape=(0,), dtype=h5py.string_dtype())) == 1
        tags = pa._StringColumn(np.array([1, 0], np.uint8), ["execution", "conditioning"])
        assert tags[:].tolist() == ["conditioning", "execution"]
