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
ADMISSION=$2
MANIFEST=$3
MANIFEST_SHA=$4
SPEC=$5
SPEC_SHA=$6
DRIVER=$7
OUTPUT=$8
[[ ! -e "$OUTPUT" ]] || exit 70
mkdir -p "${OUTPUT}.launcher" || exit 70
scontrol show job "$SLURM_JOB_ID" > "${OUTPUT}.launcher/allocation-$SLURM_JOB_ID.txt" || exit 70
"$PYTHON" "$ADMISSION" --manifest "$MANIFEST" --manifest-sha256 "$MANIFEST_SHA" --unit rescal --gpu-check > "${OUTPUT}.launcher/admission-$SLURM_JOB_ID.json" || exit 70
"$PYTHON" -u "$DRIVER" --spec "$SPEC" --spec-sha256 "$SPEC_SHA"
result=$?
printf '%s\n' "$result" > "${OUTPUT}.launcher/exit-$SLURM_JOB_ID.txt"
exit "$result"
