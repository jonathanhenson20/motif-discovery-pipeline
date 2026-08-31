#!/bin/bash
#SBATCH --job-name=pg_contrast
#SBATCH --account=nsfmlw2026
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/clabian2/URPattern-Dataset/code/slurm/logs/contrast_%j.out
#SBATCH --error=/scratch/clabian2/URPattern-Dataset/code/slurm/logs/contrast_%j.out

set -euo pipefail

export PYTHONUNBUFFERED=1
PY=/scratch/clabian2/conda-envs/ramodel/bin/python3
CODE_DIR=/scratch/clabian2/URPattern-Dataset/code
DATASET="${1:-cocopops}"

echo "host=$(hostname) dataset=${DATASET}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
cd "$CODE_DIR"

srun "$PY" train_contrastive.py --dataset "$DATASET" \
    --num-train 3000 --num-test 800 --epochs 30 --batch-size 256
srun "$PY" viz_contrastive.py --dataset "$DATASET"

echo "done ${DATASET}"
