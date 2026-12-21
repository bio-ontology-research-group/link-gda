#!/bin/bash
#SBATCH --partition=freecycle-h100
#SBATCH --qos=freecycle
#SBATCH --gpus=nvidia_h100_80gb_hbm3:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --signal=TERM@900
#SBATCH --no-requeue
set -uo pipefail
unset SLURM_TIME_FORMAT
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
PYTHON=$1
WORKER=$2
CONFIG=$3
OUTPUT=$4
DRIVER=$5
[[ ! -e "$OUTPUT" ]] || exit 70
mkdir -p "${OUTPUT}.launcher" || exit 70
scontrol show job "$SLURM_JOB_ID" > "${OUTPUT}.launcher/allocation-$SLURM_JOB_ID.txt" || exit 70
srun --kill-on-bad-exit=1 "$PYTHON" -u "$DRIVER" --python "$PYTHON" --worker "$WORKER" --config "$CONFIG" --output "$OUTPUT"
result=$?
printf '%s\n' "$result" > "${OUTPUT}.launcher/exit-$SLURM_JOB_ID.txt"
exit "$result"
