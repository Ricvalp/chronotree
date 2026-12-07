#!/usr/bin/env bash
#SBATCH --job-name=a2a_loader_bench
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=aiq
#SBATCH --gres=gpu:b200:2
#SBATCH --cpus-per-task=64
#SBATCH --mem=192G
#SBATCH --time=03:00:00
#SBATCH --output=hpc/logs/%x_%j.out
#SBATCH --error=hpc/logs/%x_%j.err
set -euo pipefail

# Submit from the main checkout with --config and --packed-root. The optional
# STMEM_CODE_ROOT points at the benchmark checkout when students are still running.
cd "${SLURM_SUBMIT_DIR:-$PWD}"
code=${STMEM_CODE_ROOT:-$PWD}
python=${STMEM_PYTHON:-$PWD/.venv/bin/python}
export PYTHONPATH="$code/src:$code${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-64}" --cpu-bind=cores --gpu-bind=none \
    "$python" -m torch.distributed.run --standalone --nproc-per-node=2 \
    "$code/scripts/benchmark_frozen_reader.py" \
    --output "runs/benchmarks/frozen_reader_$SLURM_JOB_ID.json" "$@"
