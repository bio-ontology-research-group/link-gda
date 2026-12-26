#!/bin/bash
#SBATCH --constraint=[v100|a100]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --no-requeue
set -uo pipefail
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PYTHON=$1
WORKER=$2
CONFIG=$3
APPROVAL=$4
OUTPUT=$5
mkdir -p "${OUTPUT}.launcher" || exit 70
scontrol show job "$SLURM_JOB_ID" > "${OUTPUT}.launcher/allocation-$SLURM_JOB_ID.txt" || exit 70
resume=()
if [[ -f "$OUTPUT/IDENTITY.json" ]]; then resume=(--resume); fi
timeout --signal=TERM --kill-after=30s 10200s srun --kill-on-bad-exit=1 "$PYTHON" -u "$WORKER" --config "$CONFIG" --approval "$APPROVAL" --out "$OUTPUT" "${resume[@]}"
result=$?
printf '%s\n' "$result" > "${OUTPUT}.launcher/exit-$SLURM_JOB_ID.txt"
exit "$result"
