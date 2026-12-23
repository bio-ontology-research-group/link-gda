#!/bin/bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --no-requeue
set -uo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
PYTHON=$1
WORKER=$2
CONFIG=$3
APPROVAL=$4
OUTPUT=$5
mkdir -p "${OUTPUT}.launcher" || exit 70
scontrol show job "$SLURM_JOB_ID" > "${OUTPUT}.launcher/allocation-$SLURM_JOB_ID.txt" || exit 70
if [[ -e "$OUTPUT/progress.json" ]]; then
    srun --kill-on-bad-exit=1 timeout --signal=TERM --kill-after=30 10200 "$PYTHON" -u "$WORKER" --config "$CONFIG" --approval "$APPROVAL" --out "$OUTPUT" --device cpu --max-seconds 9600 --resume
else
    [[ ! -e "$OUTPUT" ]] || exit 70
    srun --kill-on-bad-exit=1 timeout --signal=TERM --kill-after=30 10200 "$PYTHON" -u "$WORKER" --config "$CONFIG" --approval "$APPROVAL" --out "$OUTPUT" --device cpu --max-seconds 9600
fi
result=$?
printf '%s\n' "$result" > "${OUTPUT}.launcher/exit-$SLURM_JOB_ID.txt"
exit "$result"
