#!/usr/bin/env bash
#SBATCH --job-name=a2a_pack
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=hpc/logs/%x_%A_%a.out
#SBATCH --error=hpc/logs/%x_%A_%a.err
#SBATCH --signal=B:USR1@180
set -euo pipefail

repo=${SLURM_SUBMIT_DIR:-$PWD}
code=${STMEM_CODE_ROOT:-$repo}
python=${STMEM_PYTHON:-$repo/.venv/bin/python}
cd "$code"
export PYTHONPATH="$code/src:$code"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
stop="$repo/hpc/logs/${SLURM_JOB_ID:?}.stop"
exec bash "$code/hpc/run_job.sh" "$stop" \
    "$python" -u -m stmem.data.packed_arrays "$@" \
    --task-index "${SLURM_ARRAY_TASK_ID:?}" --stop-file "$stop"
