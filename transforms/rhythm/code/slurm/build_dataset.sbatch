#!/bin/bash
#SBATCH --job-name=pg_build
#SBATCH --account=nsfmlw2026
#SBATCH --partition=standard
#SBATCH --array=0-3
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/clabian2/URPattern-Dataset/code/slurm/logs/build_%A_%a.out
#SBATCH --error=/scratch/clabian2/URPattern-Dataset/code/slurm/logs/build_%A_%a.out

set -euo pipefail

export PYTHONUNBUFFERED=1
DATASETS=(cocopops essen nottingham)
DATASET="${DATASETS[$SLURM_ARRAY_TASK_ID]}"

PY=/scratch/clabian2/conda-envs/ramodel/bin/python3
CODE_DIR=/scratch/clabian2/URPattern-Dataset/code

echo "host=$(hostname) task=${SLURM_ARRAY_TASK_ID} dataset=${DATASET} start=$(date)"
cd "$CODE_DIR"

srun "$PY" build_dataset.py --source "$DATASET"

echo "done ${DATASET} end=$(date)"
