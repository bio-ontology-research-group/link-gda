#!/bin/bash
#SBATCH --constraint=v100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --signal=TERM@900
#SBATCH --no-requeue
set -uo pipefail
trap ':' TERM
unset SLURM_TIME_FORMAT
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PYTHON=$1
SOURCE=$2
CONFIG=$3
OUTPUT=$4
RECEIPTS="${OUTPUT}.launcher"
mkdir -p "$RECEIPTS"
scontrol show job "$SLURM_JOB_ID" > "$RECEIPTS/allocation-$SLURM_JOB_ID.txt"
if ! srun --kill-on-bad-exit=1 "$PYTHON" -c 'import torch,numpy; assert torch.cuda.get_device_name()=="Tesla V100-SXM2-32GB"; assert torch.__version__=="2.6.0+cu124" and torch.version.cuda=="12.4" and numpy.__version__=="1.26.4"'; then
    printf '%s\n' 83 > "$RECEIPTS/exit-$SLURM_JOB_ID.txt"
    exit 83
fi
srun --kill-on-bad-exit=1 "$PYTHON" -u "$SOURCE/code/kg_backbone_pilot/run.py" --config "$CONFIG" --output "$OUTPUT" "${@:5}"
result=$?
printf '%s\n' "$result" > "$RECEIPTS/exit-$SLURM_JOB_ID.txt"
exit "$result"
