"""Share verified CLIP descriptor files among training jobs on one compute node."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess

from stmem.config import load_config
from stmem.data.stage_features import stage_feature_cache
from stmem.vision.frozen import resolve_visual_features


def check_local_disk(scratch: Path, source: Path) -> None:
    if not scratch.is_absolute() or not scratch.is_dir():
        raise ValueError(f"Expected an existing absolute scratch directory: {scratch}")
    if scratch.stat().st_dev == source.stat().st_dev:
        raise ValueError(f"Scratch and the shared descriptors use the same filesystem: {scratch}")
    mount = subprocess.check_output(
        ["findmnt", "--json", "--target", str(scratch), "--output", "FSTYPE,SOURCE"], text=True
    )
    filesystem, = json.loads(mount)["filesystems"]
    # findmnt can append a btrfs subvolume in square brackets to the device.
    device = Path(filesystem["source"].split("[", 1)[0])
    if filesystem["fstype"] not in {"ext2", "ext3", "ext4", "xfs", "btrfs"} or not device.is_block_device():
        raise ValueError(f"Expected a block-backed local filesystem at {scratch}, found {filesystem}")


def _lock_file(path):
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    return os.fdopen(fd, "r+b")


@contextmanager
def _residency(private):
    private.mkdir(mode=0o700, exist_ok=True)
    info = private.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700:
        raise ValueError(f"Expected a user-owned private directory with mode 0700: {private}")
    # Always retain these lock inodes, including when a new job is waiting for cleanup.
    with _lock_file(private / "residency.lock") as lease:
        fcntl.flock(lease, fcntl.LOCK_SH)
        try:
            yield lease
        finally:
            fcntl.flock(lease, fcntl.LOCK_UN)
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass  # Another job still needs the descriptors and owns cleanup.
            else:
                cache = private / "chronotree_features"
                if cache.exists():
                    shutil.rmtree(cache)


class _StagingStopped(Exception):
    pass


@contextmanager
def _watch_stop_file(path):
    # A single large task copy or waiting for the writer lock can outlast the
    # scheduler's signal grace period. Unwind the stager while its cleanup is active.
    if not path:
        yield
        return
    stop_file = Path(path)

    def check(*_):
        if stop_file.exists():
            signal.setitimer(signal.ITIMER_REAL, 0)
            raise _StagingStopped

    previous = signal.signal(signal.SIGALRM, check)
    try:
        check()
        signal.setitimer(signal.ITIMER_REAL, 1, 1)
        yield
        check()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _progress(event):
    if event.get("phase") == "space_check":
        disk = shutil.disk_usage(event["path"])
        pending = event["required_bytes"]
        reserve = disk.total // 10
        event = {**event, "reserve_bytes": reserve}
        if pending and disk.free < pending + reserve:
            raise OSError(
                f"Insufficient local scratch: need {pending:,} new bytes plus {reserve:,} reserve; "
                f"have {disk.free:,} at {event['path']}"
            )
    print(json.dumps(event), flush=True)


def run(config_path: Path, scratch_root: Path, command: list[str]) -> int:
    config = load_config(config_path)
    features = resolve_visual_features(config)
    if features["mode"] != "clip_rn50_layer1":
        raise ValueError("Staged training requires a CLIP descriptor cache")
    check_local_disk(scratch_root, Path(features["cache_dir"]))
    private = scratch_root / f"a2a-live-features-{os.getuid()}"
    with _residency(private) as lease:
        try:
            with (
                _watch_stop_file(os.environ.get("STMEM_STOP_FILE")),
                _lock_file(private / "copy.lock") as writer,
            ):
                # Serialize capacity reservations even for different cache identities.
                fcntl.flock(writer, fcntl.LOCK_EX)
                # SIGKILL can leave a private temporary copy that occupies space.
                for directory, _, filenames in os.walk(private, followlinks=False):
                    for filename in filenames:
                        if re.fullmatch(r".+\.(?:h5|json)\.partial\.\d+\.[0-9a-f]{32}", filename):
                            (Path(directory) / filename).unlink()
                report = stage_feature_cache(config, private, progress=_progress)
        except _StagingStopped:
            print("Stop requested during descriptor staging", flush=True)
            return 75
        env = {**os.environ, "STMEM_FEATURE_CACHE_ROOT": str(report["path"])}
        result = subprocess.run(command, env=env, pass_fds=(lease.fileno(),))
        return result.returncode if result.returncode >= 0 else 128 - result.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch-root", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("Provide the training command after --")
    return run(args.config, args.scratch_root, command)


if __name__ == "__main__":
    raise SystemExit(main())
