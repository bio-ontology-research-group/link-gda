#!/bin/bash
#SBATCH --constraint=[v100|a100]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --no-requeue
set -uo pipefail
trap ':' TERM
unset SLURM_TIME_FORMAT
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PYTHON=$1
WORKER=$2
CONFIG=$3
OUTPUT=$4
RECEIPTS="${OUTPUT}.launcher"
mkdir -p "$RECEIPTS"
scontrol show job "$SLURM_JOB_ID" > "$RECEIPTS/allocation-$SLURM_JOB_ID.txt" || exit 70
scontrol show config > "$RECEIPTS/site-$SLURM_JOB_ID.txt" || exit 70
grep -Eq 'OverTimeLimit[[:space:]]*=[[:space:]]*60' "$RECEIPTS/site-$SLURM_JOB_ID.txt" || exit 70
START=$(squeue -h -j "$SLURM_JOB_ID" -o '%S') || exit 70
[[ -n "$START" && "$START" != "N/A" ]] || exit 70
START_EPOCH=$(date -d "$START" +%s) || exit 70
[[ "$START_EPOCH" =~ ^[0-9]+$ ]] || exit 70
STOP_EPOCH=$((START_EPOCH + 13200))
((STOP_EPOCH > $(date +%s))) || exit 70
srun --kill-on-bad-exit=1 "$PYTHON" -u "$WORKER" --config "$CONFIG" --output "$OUTPUT" --allocation-stop-at "$STOP_EPOCH"
result=$?
printf '%s\n' "$result" > "$RECEIPTS/exit-$SLURM_JOB_ID.txt"
exit "$result"
