#!/bin/bash
#SBATCH --job-name=pg_feats
#SBATCH --account=nsfmlw2026
#SBATCH --partition=standard
#SBATCH --array=0-3
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/clabian2/URPattern-Dataset/code/slurm/logs/feats_%A_%a.out
#SBATCH --error=/scratch/clabian2/URPattern-Dataset/code/slurm/logs/feats_%A_%a.out

set -euo pipefail

DATASETS=(cocopops essen nottingham)
DATASET="${DATASETS[$SLURM_ARRAY_TASK_ID]}"

PY=/scratch/clabian2/conda-envs/ramodel/bin/python3
CODE_DIR=/scratch/clabian2/URPattern-Dataset/code

echo "host=$(hostname) task=${SLURM_ARRAY_TASK_ID} dataset=${DATASET}"
cd "$CODE_DIR"

srun "$PY" extract_features.py --dataset "$DATASET" --num 300 --device cpu --seed 0
srun "$PY" viz_features.py --dataset "$DATASET" --method tsne --seed 0

echo "done ${DATASET}"
