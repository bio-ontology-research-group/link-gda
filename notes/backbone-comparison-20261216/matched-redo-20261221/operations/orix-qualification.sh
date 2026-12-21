#!/bin/bash
#SBATCH --partition=batch-h100
#SBATCH --qos=batch
#SBATCH --gpus=nvidia_h100_80gb_hbm3:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
set -uo pipefail
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
PYTHON=$1
PREFLIGHT=$2
SPEC=$3
SPEC_SHA256=$4
DRIVER=$5
srun --kill-on-bad-exit=1 "$PYTHON" "$DRIVER" --preflight "$PREFLIGHT" --spec "$SPEC" --spec-sha256 "$SPEC_SHA256"
exit "$?"
