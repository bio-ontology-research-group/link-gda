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
trap ':' TERM
unset SLURM_TIME_FORMAT
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
PYTHON=$1
WORKER=$2
CONFIG=$3
OUTPUT=$4
RECEIPTS="${OUTPUT}.launcher"
mkdir -p "$RECEIPTS"
scontrol show job "$SLURM_JOB_ID" > "$RECEIPTS/allocation-$SLURM_JOB_ID.txt" || exit 70
START=$(squeue -h -j "$SLURM_JOB_ID" -o '%S') || exit 70
[[ -n "$START" && "$START" != "N/A" ]] || exit 70
START_EPOCH=$(date -d "$START" +%s) || exit 70
[[ "$START_EPOCH" =~ ^[0-9]+$ ]] || exit 70
STOP_EPOCH=$((START_EPOCH + 9900))
((STOP_EPOCH > $(date +%s))) || exit 70
srun --kill-on-bad-exit=1 "$PYTHON" -u "$WORKER" --config "$CONFIG" --output "$OUTPUT" --allocation-stop-at "$STOP_EPOCH"
result=$?
printf '%s\n' "$result" > "$RECEIPTS/exit-$SLURM_JOB_ID.txt"
exit "$result"
