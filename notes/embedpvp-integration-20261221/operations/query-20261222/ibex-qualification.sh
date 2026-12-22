#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --constraint=[v100|a100]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --signal=TERM@900
#SBATCH --no-requeue
set -uo pipefail
unset SLURM_TIME_FORMAT
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PYTHON=$1
DRIVER=$2
WORKER=$3
CONFIG=$4
OUTPUT=$5
[[ ! -e "$OUTPUT" ]] || exit 70
mkdir -p "${OUTPUT}.launcher" || exit 70
scontrol show job "$SLURM_JOB_ID" > "${OUTPUT}.launcher/allocation-$SLURM_JOB_ID.txt" || exit 70
srun --kill-on-bad-exit=1 "$PYTHON" -u "$DRIVER" --worker "$WORKER" --config "$CONFIG" --output "$OUTPUT"
result=$?
printf '%s\n' "$result" > "${OUTPUT}.launcher/exit-$SLURM_JOB_ID.txt"
exit "$result"
