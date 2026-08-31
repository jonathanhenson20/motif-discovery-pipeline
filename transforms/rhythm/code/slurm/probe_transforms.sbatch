#!/bin/bash
#SBATCH --job-name=rt_probe
#SBATCH --account=nsfmlw2026
#SBATCH --partition=standard
#SBATCH --array=0-3
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/clabian2/URPattern-Dataset/code/slurm/logs/probe_%A_%a.out
#SBATCH --error=/scratch/clabian2/URPattern-Dataset/code/slurm/logs/probe_%A_%a.out

set -euo pipefail

DATASETS=(cocopops essen nottingham)
DATASET="${DATASETS[$SLURM_ARRAY_TASK_ID]}"

PY=/scratch/clabian2/conda-envs/ramodel/bin/python3
CODE_DIR=/scratch/clabian2/URPattern-Dataset/code

echo "host=$(hostname) task=${SLURM_ARRAY_TASK_ID} dataset=${DATASET}"
cd "$CODE_DIR"
srun "$PY" probe_transforms.py --dataset "$DATASET" --min-notes 1
echo "done ${DATASET}"
