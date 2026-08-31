#!/bin/bash
# Re-extract PatternGraph features for all datasets at 1/2/4-bar after the
# rhythm-transform definitions changed. Array over datasets; each task loops bars.
#
#   sbatch extract_features_grid.sbatch
#
#SBATCH --job-name=pg_extract
#SBATCH --account=nsfmlw2026
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --array=0-3
#SBATCH --output=/scratch/clabian2/URPattern-Dataset/code/slurm/logs/extract_%A_%a.out
#SBATCH --error=/scratch/clabian2/URPattern-Dataset/code/slurm/logs/extract_%A_%a.out

set -euo pipefail
export PYTHONUNBUFFERED=1

DATASETS=(cocopops essen nottingham)
DATASET="${DATASETS[$SLURM_ARRAY_TASK_ID]}"
PY=/scratch/clabian2/conda-envs/ramodel/bin/python3
CODE=/scratch/clabian2/URPattern-Dataset/code

echo "=== host=$(hostname) task=${SLURM_ARRAY_TASK_ID} dataset=${DATASET} start=$(date) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
cd "$CODE"

BARS_LIST="${BARS_LIST:-1 2 4}"
for BARS in $BARS_LIST; do
    echo "--- extract_features ${DATASET} ${BARS}-bar ---"
    srun "$PY" extract_features.py \
        --dataset "$DATASET" \
        --num 300 \
        --chunk-bars "$BARS" \
        --device cuda \
        --seed 0 \
        --save-node-embs \
        --node-emb-patterns 40
done

echo "=== done ${DATASET} end=$(date) ==="
