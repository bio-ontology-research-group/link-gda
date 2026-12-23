#!/bin/bash
#SBATCH --partition=batch-h100
#SBATCH --qos=batch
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
SOURCE=$2
CONFIG=$3
OUTPUT=$4
ADMISSION=$5
MANIFEST=$6
MANIFEST_SHA=$7
UNIT=$8
RECEIPTS="${OUTPUT}.launcher"
mkdir -p "$RECEIPTS" || exit 70
scontrol show job "$SLURM_JOB_ID" > "$RECEIPTS/allocation-$SLURM_JOB_ID.txt" || exit 70
"$PYTHON" "$ADMISSION" --manifest "$MANIFEST" --manifest-sha256 "$MANIFEST_SHA" --unit "$UNIT" --gpu-check > "$RECEIPTS/admission-$SLURM_JOB_ID.json" || exit 70
srun --kill-on-bad-exit=1 "$PYTHON" -u "$SOURCE/code/kg_backbone_pilot/run.py" --config "$CONFIG" --output "$OUTPUT"
result=$?
printf '%s\n' "$result" > "$RECEIPTS/exit-$SLURM_JOB_ID.txt"
exit "$result"
