"""Lossless read-only node columns for the frozen-student training loader.

The HDF5 hierarchy remains authoritative for decision roots and prefix metadata.
This derivative materializes its immutable node rows in their original order.
A worker maps one flat file per task and gathers rows by the original node index.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

import h5py
import numpy as np

from stmem.config import digest
from stmem.data.cache_builder import locked, read_json
from stmem.data.hierarchy_cache import SCALAR_FIELDS, validate_hierarchy_cache
from stmem.training.checkpoints import atomic_json, file_sha256


FIELDS = ("content_sum", "anchor", "bounds_min", "bounds_max", *SCALAR_FIELDS,
          "children", "node_id", "source", "modality")
CATEGORIES = ("source", "modality")
MAGIC = b"STMEM_NODE_ARRAYS_V1\n"
CHUNK_ROWS = 8192


def _identity(leaf_root, hierarchy_root):
    return {"format": 1, "leaf_root": str(Path(leaf_root).resolve()),
            "hierarchy_root": str(Path(hierarchy_root).resolve()),
            "leaf_manifest_sha256": file_sha256(Path(leaf_root) / "manifest.json"),
            "hierarchy_manifest_sha256": file_sha256(Path(hierarchy_root) / "manifest.json")}


def default_packed_root(leaf_root, hierarchy_root):
    return Path(hierarchy_root).resolve() / "packed_arrays" / digest(_identity(leaf_root, hierarchy_root))[:24]


def _root(leaf_root, hierarchy_root, output_root):
    return Path(output_root).resolve() if output_root is not None else default_packed_root(leaf_root, hierarchy_root)


def _published(root, identity):
    manifest = read_json(root / "manifest.json")
    marker = read_json(root / "complete.json")
    if (manifest.get("identity") != identity or manifest.get("status") != "complete"
            or marker.get("manifest_sha256") != file_sha256(root / "manifest.json")
            or marker.get("status") != "complete"
            or not manifest["tasks"] or len(set(manifest["tasks"])) != len(manifest["tasks"])
            or set(manifest["shards"]) != set(manifest["tasks"])):
        raise ValueError(f"Incomplete or incompatible packed arrays: {root}")
    return manifest


def _shard_receipt(root, task, identity, *, full_hash=False):
    shard = root / task
    receipt = read_json(shard / "complete.json")
    data = shard / "nodes.bin"
    if (receipt.get("status") != "complete" or receipt.get("task") != task
            or receipt.get("identity_sha256") != digest(identity)
            or receipt.get("layout_sha256") != file_sha256(shard / "layout.json")
            or data.stat().st_size != receipt.get("bytes")
            or (full_hash and file_sha256(data) != receipt["sha256"])):
        raise ValueError(f"Stale or corrupt packed arrays for {task}")
    return receipt


def validate_packed_arrays(leaf_root, hierarchy_root, output_root=None, *, full_hash=False):
    """Check bound source manifests, published task identities, sizes and index digests."""
    source = validate_hierarchy_cache(leaf_root, hierarchy_root)
    identity = _identity(leaf_root, hierarchy_root)
    root = _root(leaf_root, hierarchy_root, output_root)
    manifest = _published(root, identity)
    if manifest["tasks"] != source["tasks"]:
        raise ValueError("Packed arrays do not cover the configured hierarchy tasks")
    for task in manifest["tasks"]:
        receipt = _shard_receipt(root, task, identity, full_hash=full_hash)
        if (receipt != manifest["shards"][task]
                or receipt["episodes"] != source["shards"][f"{task}.h5"]["episodes"]):
            raise ValueError(f"Packed task receipt differs from the published manifest: {task}")
    return manifest


class _StringColumn:
    """Decode node IDs and dictionary codes only for the rows the reader requests."""

    def __init__(self, data, vocabulary=None):
        self.data = data
        self.vocabulary = None if vocabulary is None else np.asarray(vocabulary, dtype=object)
        self.shape = data.shape

    def __len__(self):
        return len(self.data)

    def __getitem__(self, rows):
        selected = self.data[rows]
        if self.vocabulary is not None:
            return self.vocabulary[selected]
        if isinstance(selected, np.bytes_):
            return selected.decode("utf-8")
        return np.char.decode(selected, "utf-8").astype(object)

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self[:], dtype=dtype)


class PackedArrayStore:
    """One read-only mapping per opened task, shared by the kernel across workers."""

    def __init__(self, root, *, leaf_root, hierarchy_root):
        self.root = Path(root)
        self.identity = _identity(leaf_root, hierarchy_root)
        self.manifest = _published(self.root, self.identity)
        self._tasks = {}

    def _open(self, task):
        if task not in self._tasks:
            expected = self.manifest["shards"][task]
            receipt = _shard_receipt(self.root, task, self.identity)
            if receipt != expected:
                raise ValueError(f"Packed task receipt differs from manifest: {task}")
            shard = self.root / task
            layout = read_json(shard / "layout.json")
            if len(layout) != receipt["episodes"]:
                raise ValueError(f"Incomplete packed episode directory: {task}")
            data = np.memmap(shard / "nodes.bin", dtype=np.uint8, mode="r")
            if data[:len(MAGIC)].tobytes() != MAGIC:
                raise ValueError(f"Invalid packed node file: {task}")
            self._tasks[task] = layout, data
        return self._tasks[task]

    def episode(self, task, episode_key):
        layout, data = self._open(task)
        result = {}
        for field, column in layout[episode_key]["columns"].items():
            array = np.ndarray(tuple(column["shape"]), dtype=column["dtype"],
                               buffer=data, offset=column["offset"])
            if field == "node_id" or field in CATEGORIES:
                array = _StringColumn(array, column.get("vocabulary"))
            result[field] = array
        return result

    def active_leaves(self, task, episode_key, nfull, prefix):
        layout, _ = self._open(task)
        spans = layout[episode_key]["blocks"]
        if not 0 <= nfull <= len(spans["execution"]):
            raise ValueError("Packed spans do not cover the requested completed execution blocks")
        blocks = spans["conditioning"] + spans["execution"][:nfull]
        if prefix:
            blocks.append(spans["prefix"][prefix])
        return (np.concatenate([np.arange(start, start + count, dtype=np.int64) for start, count in blocks])
                if blocks else np.empty(0, dtype=np.int64))

    def close(self):
        # Drop ownership; any outstanding array views keep their mapping alive.
        self._tasks.clear()


def _batches(dataset):
    for start in range(0, len(dataset), CHUNK_ROWS):
        yield dataset[start:start + CHUNK_ROWS]


def _id_width(dataset):
    # h5py returns UTF-8 bytes for variable-length strings. Use byte length,
    # including non-ASCII, and never truncate an ID used to break a tie.
    return max(1, max((max(map(len, rows), default=0) for rows in _batches(dataset)), default=0))


def _specs(nodes):
    specs = {}
    for field in FIELDS:
        dataset = nodes[field]
        if field == "node_id":
            dtype = np.dtype(f"S{_id_width(dataset)}")
        elif field in CATEGORIES:
            dtype = np.dtype("u1")
        else:
            dtype = dataset.dtype
            if dtype.hasobject:
                raise ValueError(f"Non-numeric hierarchy column: {field}")
        specs[field] = {"shape": list(dataset.shape), "dtype": dtype.str}
    return specs


def _offsets(specs, start):
    for spec in specs.values():
        start += -start % 64
        spec["offset"] = start
        start += int(np.prod(spec["shape"], dtype=np.int64)) * np.dtype(spec["dtype"]).itemsize
    return start


def _block_spans(episode):
    def span(block):
        return [int(block.attrs["leaf_start"]), int(block.attrs["leaf_count"])]

    blocks = episode["blocks"]
    result = {name: [span(blocks[name][k]) for k in sorted(blocks[name], key=int)]
              for name in ("conditioning", "execution")}
    result["prefix"] = {key: span(block) for key, block in blocks["prefix"].items()}
    return result


class _Interrupted(RuntimeError):
    pass


def _write_episode(stream, episode, specs, check_stop, hasher):
    def write(buffer):
        stream.write(buffer)
        hasher.update(buffer)

    for field, spec in specs.items():
        write(bytes(spec["offset"] - stream.tell()))
        vocabulary = {}
        for rows in _batches(episode["nodes"][field]):
            check_stop()
            if field in CATEGORIES:
                names, inv = np.unique(rows, return_inverse=True)
                codes = [vocabulary.setdefault(name.decode("utf-8"), len(vocabulary)) for name in names]
                if len(vocabulary) > 256:
                    raise ValueError(f"More than 256 hierarchy categories in {field}")
                rows = np.asarray(codes, dtype=np.uint8)[inv]
            write(np.ascontiguousarray(rows, dtype=spec["dtype"]).data)
        if field in CATEGORIES:
            spec["vocabulary"] = list(vocabulary)
    return {"columns": specs, "blocks": _block_spans(episode)}


def _verify_source(path, expected):
    stamp = path.stat()
    if stamp.st_size != expected["bytes"] or file_sha256(path) != expected["sha256"]:
        raise ValueError(f"Changed immutable source: {path}")
    return (stamp.st_dev, stamp.st_ino, stamp.st_size, stamp.st_mtime_ns)


def _stamp(path):
    stamp = path.stat()
    return (stamp.st_dev, stamp.st_ino, stamp.st_size, stamp.st_mtime_ns)


def _build_task(root, task, identity, leaf_shards, hierarchy_shards, check_stop):
    with locked(root / f"{task}.lock"):
        leaf = Path(identity["leaf_root"]) / f"{task}.h5"
        hierarchy = Path(identity["hierarchy_root"]) / leaf.name
        leaf_stamp = _verify_source(leaf, leaf_shards[leaf.name])
        hierarchy_stamp = _verify_source(hierarchy, hierarchy_shards[leaf.name])
        final = root / task
        if final.exists():
            _shard_receipt(root, task, identity, full_hash=True)
            return
        work = root / f".{task}.partial"
        work.mkdir(exist_ok=True)
        progress = work / "progress.json"
        state = read_json(progress) if progress.exists() else None
        if state is not None and state["identity_sha256"] != digest(identity):
            raise ValueError(f"Stale partial packed task: {task}")
        episodes = state["episodes"] if state else {}
        data = work / "nodes.bin"
        with h5py.File(hierarchy, "r") as source, data.open("r+b" if state else "w+b") as output:
            keys = sorted(source)
            if sorted(episodes) != keys[:len(episodes)] or len(keys) != hierarchy_shards[leaf.name]["episodes"]:
                raise ValueError(f"Packed and hierarchy episode coverage disagree: {task}")
            hasher = hashlib.sha256()
            if state:
                if data.stat().st_size < state["bytes"]:
                    raise ValueError(f"Truncated partial packed task: {task}")
                output.truncate(state["bytes"])
                for chunk in iter(lambda: output.read(8 * 1024 * 1024), b""):
                    hasher.update(chunk)
                if hasher.hexdigest() != state["data_sha256"]:
                    raise ValueError(f"Corrupted committed packed episode bytes: {task}")
            else:
                output.write(MAGIC)
                hasher.update(MAGIC)
            for key in keys[len(episodes):]:
                check_stop()
                episode = source[key]
                specs = _specs(episode["nodes"])
                end = _offsets(specs, output.tell())
                if end - output.tell() > shutil.disk_usage(work).free:
                    raise OSError(f"Insufficient space for packed episode {task}/{key}")
                episodes[key] = _write_episode(output, episode, specs, check_stop, hasher)
                if output.tell() != end:
                    raise ValueError(f"Packed column size mismatch: {task}/{key}")
                output.flush()
                os.fsync(output.fileno())
                atomic_json({"identity_sha256": digest(identity), "bytes": end, "episodes": episodes,
                             "data_sha256": hasher.hexdigest()}, progress)
                print(json.dumps({"event": "packed_episode_complete", "task": task, "done": len(episodes),
                                  "planned": len(keys), "bytes_written": end}), flush=True)
        if (_stamp(leaf) != leaf_stamp or _stamp(hierarchy) != hierarchy_stamp
                or _identity(identity["leaf_root"], identity["hierarchy_root"]) != identity):
            raise ValueError(f"Packed source changed during construction: {task}")
        check_stop()
        atomic_json(episodes, work / "layout.json")
        receipt = {"status": "complete", "task": task, "identity_sha256": digest(identity),
                   "episodes": len(episodes), "sha256": hasher.hexdigest(), "bytes": data.stat().st_size,
                   "writer_sha256": file_sha256(Path(__file__)),
                   "layout_sha256": file_sha256(work / "layout.json")}
        atomic_json(receipt, work / "complete.json")
        # Keep progress until atomic publication so a killed process can resume
        # even after writing the final receipt but before the directory rename.
        work.rename(final)
        (final / "progress.json").unlink(missing_ok=True)


def build_packed_arrays(leaf_root, hierarchy_root, output_root=None, *, task_index=None, stop_file=None):
    """Materialize one independent task or all tasks, publishing completed tasks atomically."""
    source = validate_hierarchy_cache(leaf_root, hierarchy_root)
    leaf_shards = read_json(Path(leaf_root) / "manifest.json")["shards"]
    identity = _identity(leaf_root, hierarchy_root)
    root = _root(leaf_root, hierarchy_root, output_root)
    tasks = source["tasks"]
    if task_index is not None and not 0 <= task_index < len(tasks):
        raise ValueError("task_index is outside the configured task list")
    root.mkdir(parents=True, exist_ok=True)
    with locked(root / ".identity.lock", wait=True):
        path = root / "identity.json"
        if path.exists():
            if read_json(path) != identity:
                raise ValueError("Output directory contains a different packed-array identity")
        elif (root / "manifest.json").exists():
            raise ValueError("Output directory already contains a different manifest")
        else:
            atomic_json(identity, path)

    def check_stop():
        if stop_file and Path(stop_file).exists():
            raise _Interrupted("Packed-array build interrupted; committed episodes are reusable")

    for task in (tasks if task_index is None else [tasks[task_index]]):
        check_stop()
        _build_task(root, task, identity, leaf_shards, source["shards"], check_stop)
    with locked(root / ".finalize.lock", wait=True):
        if all((root / task / "complete.json").is_file() for task in tasks):
            if identity != _identity(leaf_root, hierarchy_root):
                raise ValueError("Packed sources changed before publication")
            receipts = {task: _shard_receipt(root, task, identity) for task in tasks}
            manifest = {"status": "complete", "identity": identity, "tasks": tasks, "shards": receipts}
            path = root / "manifest.json"
            if path.exists() and read_json(path) != manifest:
                raise ValueError("Published packed-array manifest changed")
            if not path.exists():
                atomic_json(manifest, path)
            atomic_json({"status": "complete", "manifest_sha256": file_sha256(path)}, root / "complete.json")
    return root


def packed_array_status(leaf_root, hierarchy_root, output_root=None):
    root = _root(leaf_root, hierarchy_root, output_root)
    tasks = read_json(Path(hierarchy_root) / "manifest.json")["tasks"]
    done = [name for name in tasks if (root / name / "complete.json").is_file()]
    complete = len(done) == len(tasks) and (root / "complete.json").is_file()
    return {"status": "complete" if complete else ("incomplete" if root.exists() else "not_started"),
            "output_root": str(root), "completed_tasks": done,
            "missing_tasks": [name for name in tasks if name not in done]}


def estimate_packed_arrays(leaf_root, hierarchy_root, *, task_index=None):
    """Exact binary sizes; only shapes and node ID lengths are read during estimation."""
    tasks = validate_hierarchy_cache(leaf_root, hierarchy_root)["tasks"]
    if task_index is not None and not 0 <= task_index < len(tasks):
        raise ValueError("task_index is outside the configured task list")
    sizes = {}
    for task in (tasks if task_index is None else [tasks[task_index]]):
        end = len(MAGIC)
        with h5py.File(Path(hierarchy_root) / f"{task}.h5", "r") as source:
            for key in sorted(source):
                end = _offsets(_specs(source[key]["nodes"]), end)
        sizes[task] = end
    return {"binary_bytes": sum(sizes.values()), "binary_bytes_by_task": sizes,
            "note": "Layout JSON, receipts and transient progress metadata require additional space."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--hierarchy-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--task-index", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--estimate", action="store_true")
    mode.add_argument("--verify", action="store_true", help="Read and hash all packed node payloads")
    parser.add_argument("--stop-file", type=Path, default=os.environ.get("STMEM_STOP_FILE"))
    args = parser.parse_args()
    roots = (args.cache_root, args.hierarchy_root)
    if args.status:
        result = packed_array_status(*roots, args.output_root)
    elif args.estimate:
        result = estimate_packed_arrays(*roots, task_index=args.task_index)
    elif args.verify:
        result = validate_packed_arrays(*roots, args.output_root, full_hash=True)
    else:
        try:
            root = build_packed_arrays(*roots, args.output_root, task_index=args.task_index,
                                       stop_file=args.stop_file)
        except _Interrupted as error:
            print(str(error), flush=True)
            return 75
        result = packed_array_status(*roots, root)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
