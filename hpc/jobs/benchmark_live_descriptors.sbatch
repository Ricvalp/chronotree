#!/usr/bin/env bash
#SBATCH --job-name=a2a_live_io
#SBATCH --partition=aiq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:b200:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=hpc/logs/%x_%j.out
#SBATCH --error=hpc/logs/%x_%j.err
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
config="$PWD/hpc/generated/a2a_03/config.yaml"
output="$PWD/runs/benchmarks/live_descriptors_${SLURM_JOB_ID:?Submit from the main checkout with sbatch}.json"
mkdir -p "$(dirname "$output")"
export PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export WANDB_MODE=disabled PYTHONUNBUFFERED=1
unset STMEM_FEATURE_CACHE_ROOT

scratch=${STMEM_BENCH_SCRATCH_ROOT:-}
if [[ -n "$scratch" ]]; then
    if [[ "$scratch" != /* || ! -d "$scratch" || ! -w "$scratch" || ! -x "$scratch" ]]; then
        printf 'Explicit scratch unavailable: %s. Running the shared-storage cases.\n' "$scratch" >&2
        scratch=
    fi
elif command -v findmnt >/dev/null; then
    for candidate in "${SLURM_TMPDIR:-}" "${TMPDIR:-}"; do
        [[ "$candidate" == /* && -d "$candidate" && -w "$candidate" && -x "$candidate" ]] || continue
        # Require a local block-backed disk filesystem when choosing automatically.
        fs=$(findmnt -rn -T "$candidate" -o FSTYPE) || continue
        case "$fs" in xfs|ext[234]|btrfs) ;; *) continue ;; esac
        source=$(findmnt -rn -T "$candidate" -o SOURCE) || continue
        device=${source%%\[*}
        [[ -b "$device" ]] || continue
        scratch=$candidate
        break
    done
fi

args=(--config "$config" --output "$output")
printf 'node=%s config=%s report=%s\n' "$(hostname)" "$config" "$output"
if [[ -n "$scratch" ]]; then
    printf 'Candidate local scratch: %s\n' "$scratch"
    df -hP -- "$scratch"
    args+=(--scratch-root "$scratch")
else
    printf 'No writable local scratch identified. Running the shared-storage cases.\n'
fi

exec srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-24}" --cpu-bind=cores --gpu-bind=none \
    "$PWD/.venv/bin/python" -m torch.distributed.run --standalone --nproc-per-node=2 \
    "$PWD/scripts/benchmark_live_descriptors.py" "${args[@]}"
