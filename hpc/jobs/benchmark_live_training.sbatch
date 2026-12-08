#!/usr/bin/env bash
#SBATCH --job-name=a2a_live_train
#SBATCH --partition=aiq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:b200:2
#SBATCH --cpus-per-task=64
#SBATCH --mem=192G
#SBATCH --time=06:00:00
#SBATCH --signal=B:TERM@180
#SBATCH --output=hpc/logs/%x_%j.out
#SBATCH --error=hpc/logs/%x_%j.err
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
python="$PWD/.venv/bin/python"
pilot="$PWD/scripts/benchmark_live_training.py"
config="$PWD/hpc/generated/a2a_03/config.yaml"
output="$PWD/runs/benchmarks/live_training_${SLURM_JOB_ID:?Submit from the main checkout with sbatch}"
export PYTHONPATH="$PWD/src:$PWD" PYTHONUNBUFFERED=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export STMEM_ALLOCATED_GPUS=2
unset STMEM_RUN_ROOT STMEM_DATA_ROOT STMEM_CACHE_ROOT STMEM_FEATURE_CACHE_ROOT STMEM_PACKED_ARRAYS_ROOT
unset STMEM_STOP_FILE WANDB_RUN_ID WANDB_RESUME RANK LOCAL_RANK WORLD_SIZE

scratch=${STMEM_BENCH_SCRATCH_ROOT:-/tmp}
[[ "$scratch" == /* && -d "$scratch" && -w "$scratch" ]]
fstype=$(findmnt -rn -T "$scratch" -o FSTYPE)
source_device=$(findmnt -rn -T "$scratch" -o SOURCE)
case "$fstype" in ext[234]|xfs|btrfs) ;; *) echo "Expected node-local disk at $scratch, found $fstype" >&2; exit 1 ;; esac
[[ -b "${source_device%%\[*}" ]] || { echo "Expected a block device at $scratch, found $source_device" >&2; exit 1; }
# Lock this user's local pilot directory so simultaneous pilots cannot race the capacity check.
private="$scratch/a2a-live-pilot-$UID"
if ! mkdir -m 700 -- "$private" 2>/dev/null; then
    [[ -d "$private" && ! -L "$private" && -O "$private" && $(stat -c %a -- "$private") == 700 ]]
fi
exec 9<"$private"
flock -n 9 || { echo "Another staging pilot is using $private on this node" >&2; exit 1; }

local_copy=$(mktemp -d -- "$private/job.${SLURM_JOB_ID}.XXXXXXXX")
child=
cleanup() {
    if [[ -n "$child" ]]; then
        kill -TERM "$child" 2>/dev/null || true
        wait "$child" 2>/dev/null || true
    fi
    rm -rf -- "$local_copy"
}
trap cleanup EXIT
trap 'exit 143' TERM HUP
trap 'exit 130' INT
run_child() {
    "$@" &
    child=$!
    wait "$child"
    child=
}

check_space() {
    "$python" - "$config" "$local_copy" <<'PY'
import shutil
import sys
from pathlib import Path
from stmem.config import load_config
from stmem.vision.frozen import resolve_visual_features

cfg = load_config(sys.argv[1])
source = Path(resolve_visual_features(cfg)["cache_dir"])
scratch = Path(sys.argv[2])
if source.stat().st_dev == scratch.stat().st_dev:
    raise SystemExit("Shared descriptors and scratch are on the same filesystem")
size = sum((source / f"{task}.h5").stat().st_size for task in cfg["data"]["tasks"])
disk = shutil.disk_usage(scratch)
reserve = disk.total // 10
print(f"Cache {size / 2**30:.1f} GiB; free {disk.free / 2**30:.1f} GiB; "
      f"keeping {reserve / 2**30:.1f} GiB free on the local filesystem", flush=True)
if disk.free < size + reserve:
    raise SystemExit("Insufficient space on this allocation for the full-cache pilot")
PY
}

train_case() {
    local mode=$1 start
    echo "Running $mode training on $(hostname); pilot output: $output"
    start=$("$python" -c 'import time; print(time.monotonic())')
    run_child srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores --gpu-bind=none \
        "$python" -m torch.distributed.run --standalone --nproc-per-node=2 \
        -m stmem.train --config "$output/$mode.yaml" --stage compact --attention-every 0
    "$python" -c 'import sys,time; print(time.monotonic() - float(sys.argv[1]))' "$start" \
        > "$output/${mode}_wall_seconds.txt"
}

check_space
srun --ntasks=1 --gpu-bind=none "$python" - <<'PY'
import torch
if torch.cuda.device_count() < 2:
    raise SystemExit("The pilot needs two visible CUDA devices")
for index in range(2):
    torch.empty(1, device=f"cuda:{index}")
    print(f"GPU {index}: {torch.cuda.get_device_name(index)}", flush=True)
PY
"$python" "$pilot" prepare --config "$config" --output "$output"
train_case shared
check_space
echo "Copying and verifying the feature cache in $local_copy"
run_child "$python" -m stmem.data.stage_features --config "$output/staged.yaml" \
    --scratch-root "$local_copy" > "$output/staging.json"
STMEM_FEATURE_CACHE_ROOT=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["path"])' "$output/staging.json")
export STMEM_FEATURE_CACHE_ROOT
train_case staged
"$python" "$pilot" report --output "$output"
