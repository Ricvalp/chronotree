"""Ordered, bounded CPU prefetch for policy training.

Only raw observations and their packed CPU tensors enter workers. Sampling uses
the already validated action-only index, so workers never rebuild that index,
initialize CUDA, or access the model/tracker. The dedicated loader RNG does not
consume training RNG state when workers start or a checkpoint is resumed.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import count
from numbers import Integral
import os
import time

import torch
from torch.utils.data import DataLoader, Dataset

from stmem.config import uses_live_student_tokenizer
from stmem.models.batched_policy import PackedPolicyBatch, pack_policy_batch
from stmem.training.data import rank_positions


def positive_prefetch_factor(value):
    """Parse the runtime queue depth without changing scientific config hashes."""
    if isinstance(value, bool) or not isinstance(value, (str, Integral)):
        raise argparse.ArgumentTypeError("prefetch factor must be a positive integer")
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise argparse.ArgumentTypeError("prefetch factor must be a positive integer") from error
    if result < 1:
        raise argparse.ArgumentTypeError("prefetch factor must be a positive integer")
    return result


def runtime_loader_settings(cfg, prefetch_factor=None, workers=None):
    """Queue sizing does not change deterministic sample positions or order."""
    factor = positive_prefetch_factor(
        cfg["training"].get("prefetch_factor", 1) if prefetch_factor is None else prefetch_factor)
    if workers is None:
        workers = cfg["training"].get("workers", 0)
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 0:
        raise ValueError("Loader workers per rank must be a nonnegative integer")
    return {"workers": workers, "prefetch_factor": factor, "prefetch_capacity_rank": workers * factor}


@dataclass
class LoadedBatch:
    positions: tuple[int, ...]
    packed: PackedPolicyBatch
    load_seconds: float
    pack_seconds: float
    worker_pid: int


class _PolicyDataset(Dataset):
    def __init__(self, data, block_size):
        # TrainingData contains paths and index metadata, never live HDF5
        # handles. Its method LRU caches are not serialized into spawn workers.
        self.data = data
        self.block_size = block_size

    def __getitem__(self, positions):
        started = time.perf_counter()
        decisions = self.data.sample_positions(positions)
        loaded = time.perf_counter()
        packed = pack_policy_batch(decisions, self.block_size, model_config=self.data.cfg["model"])
        if uses_live_student_tokenizer(self.data.cfg):
            from stmem.models.random_tree_batch import prepare_tree_cut

            packed.tree_cut = prepare_tree_cut(self.data.cfg, packed, positions)
        return LoadedBatch(
            tuple(positions), packed, loaded - started, time.perf_counter() - loaded, os.getpid()
        )


class _Microbatches:
    def __init__(self, start, steps, batch, rank, world, microbatch):
        self.start, self.steps = start, steps
        self.batch, self.rank, self.world = batch, rank, world
        self.microbatch = microbatch

    def __iter__(self):
        steps = count(self.start) if self.steps is None else range(self.start, self.steps)
        for step in steps:
            positions = rank_positions(step, self.batch, self.rank, self.world)
            for offset in range(0, len(positions), self.microbatch):
                yield tuple(positions[offset : offset + self.microbatch])

    def __len__(self):
        if self.steps is None:
            raise TypeError("An open-ended policy sampler has no finite length")
        local_n = self.batch // self.world
        return (self.steps - self.start) * ((local_n + self.microbatch - 1) // self.microbatch)


def _identity(value):
    return value


def _initialize_worker(_worker_id):
    # DataLoader also sets Torch threads to one. Be explicit: each rank has its
    # own workers, and the Slurm CPU allocation is shared across all ranks.
    torch.set_num_threads(1)


class PolicyBatchLoader:
    """One persistent loader per rank, yielding the original sampler positions.

    At most ``workers * prefetch_factor`` microbatches are queued or being
    prepared, in addition to the consumer's batch. FP16 retains the current
    optimizer update's CPU batches for overflow retries; other precisions do not.
    Prefetched future updates are disposable, never checkpointed sampler state.
    ``steps=None`` continues sampling until the caller stops, with the same
    bounded prefetch queue and deterministic optimizer-step positions.
    """

    def __init__(self, data, *, start, steps, batch, rank, world, microbatch, retain_for_retry=False,
                 prefetch_factor=None, workers=None):
        self.data = data
        self.start, self.steps = start, steps
        self.batch, self.rank, self.world = batch, rank, world
        self.microbatch = microbatch
        settings = runtime_loader_settings(data.cfg, prefetch_factor, workers)
        self.workers = settings["workers"]
        self.prefetch_factor = settings["prefetch_factor"]
        self.retain_for_retry = retain_for_retry
        self._loader = None
        self._iterator = None
        self._next_step = start
        self._last_step = None
        self._retry_batches = []
        self._update_complete = True
        self._closed = False

    @property
    def prefetch_capacity(self):
        return self.workers * self.prefetch_factor

    def __enter__(self):
        if self._closed or self._loader is not None:
            raise RuntimeError("A policy loader can only be started once")
        sampler = _Microbatches(self.start, self.steps, self.batch, self.rank, self.world, self.microbatch)
        kwargs = {}
        if self.workers:
            kwargs.update(
                multiprocessing_context="spawn",
                persistent_workers=True,
                prefetch_factor=self.prefetch_factor,
                worker_init_fn=_initialize_worker,
            )
        generator = torch.Generator().manual_seed(self.data.cfg["seed"] + self.rank)
        self._loader = DataLoader(
            _PolicyDataset(self.data, self.data.cfg["model"]["block_size"]),
            batch_size=None,
            sampler=sampler,
            collate_fn=_identity,
            num_workers=self.workers,
            generator=generator,
            in_order=True,
            **kwargs,
        )
        # Avoid starting processes for a checkpoint already at the final step.
        if self.steps is None or len(sampler):
            try:
                self._iterator = iter(self._loader)
            except BaseException:
                self.close()
                raise
        return self

    def read_update(self, step):
        """Yield one update in order, or replay its CPU batches after overflow."""
        if self._closed or self._iterator is None:
            raise RuntimeError("Policy loader is not active")
        if step == self._last_step and self._update_complete and self.retain_for_retry:
            yield from self._retry_batches
            return
        if step != self._next_step or not self._update_complete:
            raise ValueError("Policy batches must be consumed at consecutive optimizer boundaries")
        self._last_step = step
        self._update_complete = False
        self._retry_batches = []
        positions = rank_positions(step, self.batch, self.rank, self.world)
        for offset in range(0, len(positions), self.microbatch):
            prepared = next(self._iterator)
            if prepared.positions != tuple(positions[offset : offset + self.microbatch]):
                raise RuntimeError("Prefetch changed the deterministic training sample order")
            if self.retain_for_retry:
                self._retry_batches.append(prepared)
            if offset + self.microbatch >= len(positions):
                # Set this before yielding the last batch: callers may consume
                # exactly N batches without requesting the StopIteration.
                self._next_step = step + 1
                self._update_complete = True
            yield prepared

    def close(self):
        if self._closed:
            return
        self._closed = True
        iterator, self._iterator = self._iterator, None
        try:
            if self.workers and iterator is not None:
                # Torch 2.9.1 has no public explicit close for persistent
                # iterators. Use its shutdown protocol (also used by __del__)
                # now, including on safe-stop/errors, rather than waiting for GC.
                try:
                    if self.steps is None or self._next_step < self.steps:
                        self._drain_pending(iterator)
                finally:
                    iterator._shutdown_workers()
                    for worker in iterator._workers:
                        worker.join(timeout=5)
        finally:
            self._loader = None
            self._retry_batches.clear()

    def _drain_pending(self, iterator):
        # Early finite stops and endless samplers can both have queued work.
        # Stop refilling and receive the bounded outstanding tensor transfers before workers
        # exit; Torch 2.9 can abort its IPC feeder with transfers still active.
        # Keep cleanup bounded even if a shared-storage read is stuck. This uses
        # the same pinned Torch iterator internals as explicit shutdown above.
        iterator._sampler_iter = iter(())
        original_timeout = iterator._timeout
        deadline = time.monotonic() + 5
        try:
            for _ in range(self.prefetch_capacity + 1):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                iterator._timeout = remaining
                try:
                    next(iterator)
                except StopIteration:
                    break
                except RuntimeError as error:
                    if str(error).startswith("DataLoader timed out after "):
                        break  # Fall back to Torch's bounded worker shutdown.
                    raise
        finally:
            iterator._timeout = original_timeout

    def __exit__(self, *_exc):
        self.close()
