#!/usr/bin/env bash
#SBATCH --job-name=a2a_router_eval
#SBATCH --partition=aiq
#SBATCH --gres=gpu:b200:4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=192G
#SBATCH --time=36:00:00
#SBATCH --output=hpc/logs/%x_%A_%a.out
#SBATCH --error=hpc/logs/%x_%A_%a.err
#SBATCH --signal=B:USR1@180
set -euo pipefail

# Submit from the main checkout. A zero-based array selects one student per allocation.
cd "${SLURM_SUBMIT_DIR:-$PWD}"
repo=$PWD
code=${STMEM_CODE_ROOT:-$repo}
python=${STMEM_PYTHON:-$repo/.venv/bin/python}
options=()
workers=4
while (( $# )); do
    case "$1" in
        --include-random|--log-to-training-run) options+=("$1"); shift ;;
        --workers-per-gpu)
            if [[ ! ${2:-} =~ ^[1-9][0-9]*$ ]]; then
                echo "--workers-per-gpu requires a positive integer" >&2
                exit 64
            fi
            workers=$2
            shift 2 ;;
        --) shift; break ;;
        -*) echo "Unknown sweep option: $1" >&2; exit 64 ;;
        *) break ;;
    esac
done
runs=("$@")
index=${SLURM_ARRAY_TASK_ID:-0}
if (( $# == 0 || index >= $# )) || [[ $# -gt 1 && -z ${SLURM_ARRAY_TASK_ID:-} ]]; then
    echo "Usage: sbatch [--array=0-N%1] $0 [--include-random] [--log-to-training-run] [--workers-per-gpu N] RUN_DIR [RUN_DIR ...]" >&2
    exit 64
fi
run_dir=$(realpath -e -- "${runs[index]}")
export PYTHONPATH="$code/src:$code${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export WANDB_PROJECT="${WANDB_PROJECT:-chronotree-routers}"
unset WANDB_RUN_ID WANDB_RESUME STMEM_FEATURE_CACHE_ROOT RANK LOCAL_RANK WORLD_SIZE
export STMEM_STOP_FILE="$repo/hpc/logs/${SLURM_JOB_ID}.stop"
cd "$code"
exec bash "$code/hpc/run_job.sh" "$STMEM_STOP_FILE" \
    srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-64}" --cpu-bind=cores --gpu-bind=none \
    "$python" -u scripts/evaluate_student_routers.py \
    --run-dir "$run_dir" --num-gpus "${SLURM_GPUS_ON_NODE:-4}" --workers-per-gpu "$workers" "${options[@]}"
