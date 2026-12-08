"""Stage only the sampled CLIP descriptor bytes for a bounded I/O comparison."""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import replace
import os
from pathlib import Path
import shutil
import tempfile
import time

from stmem.data.feature_cache import FEATURE_DIM, FeatureRow
from stmem.data.stage_features import COPY_BLOCK_BYTES, RESERVE_BYTES


@contextmanager
def stage_sample(rows, scratch_root):
    """Map original rows to byte-identical slices in temporary per-source files.

    Source extents are read in offset order. Consecutive rows stay contiguous;
    gaps between sampled extents are removed from the local files.
    """
    started = time.perf_counter()
    root = Path(scratch_root)
    if not root.is_absolute() or not root.is_dir():
        raise ValueError(f"Provide an existing absolute scratch directory: {root}")
    by_source = defaultdict(set)
    for row in rows:
        if row is None:
            continue
        if not isinstance(row, FeatureRow) or row.point_count <= 0 or row.offset < 0:
            raise ValueError(f"Invalid sampled descriptor row: {row!r}")
        by_source[row.path].add(row)

    with tempfile.TemporaryDirectory(prefix="stmem_descriptor_probe_", dir=root) as temporary:
        remap = {}
        plans = []
        total_bytes = 0
        for index, (source, source_rows) in enumerate(sorted(by_source.items())):
            destination = Path(temporary) / f"source_{index}.fp16"
            extents = []
            written = 0
            for row in sorted(source_rows, key=lambda value: value.offset):
                start = row.offset
                end = start + row.point_count * FEATURE_DIM * 2
                if extents and start <= extents[-1][1]:
                    extent_start, previous_end = extents[-1]
                    local_offset = written - (previous_end - start)
                    end = max(end, previous_end)
                    extents[-1] = (extent_start, end)
                    written += end - previous_end
                else:
                    local_offset = written
                    extents.append((start, end))
                    written += end - start
                remap[row] = replace(row, path=str(destination), offset=local_offset)
            plans.append((Path(source), destination, extents))
            total_bytes += written

        free = shutil.disk_usage(temporary).free
        if total_bytes + RESERVE_BYTES > free:
            raise OSError(f"Sample needs {total_bytes:,} bytes plus {RESERVE_BYTES:,} reserve; "
                          f"only {free:,} bytes are free at {root}")
        for source, destination, extents in plans:
            with source.open("rb") as reader, destination.open("xb") as writer:
                before = os.fstat(reader.fileno())
                if extents[-1][1] > before.st_size:
                    raise ValueError(f"Truncated descriptor source: {source}")
                for start, end in extents:
                    reader.seek(start)
                    remaining = end - start
                    while remaining:
                        chunk = reader.read(min(remaining, COPY_BLOCK_BYTES))
                        if not chunk:
                            raise EOFError(f"Short descriptor read from {source} at {reader.tell()}")
                        writer.write(chunk)
                        remaining -= len(chunk)
                writer.flush()
                os.fsync(writer.fileno())
                after = os.fstat(reader.fileno())
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise ValueError(f"Descriptor source changed during staging: {source}")

        yield remap, {
            "staged_bytes": total_bytes,
            "staging_seconds": time.perf_counter() - started,
            "source_files": len(plans),
            "sampled_extents": sum(len(extents) for _, _, extents in plans),
            "layout": "Sampled FP16 extents packed in source-offset order, one temporary file per source",
        }
