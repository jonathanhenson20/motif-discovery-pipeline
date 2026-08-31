#!/bin/bash
# Contrastive grid at all three granularities, with the transform-labeled viz.
# Array over datasets; each task runs {2,4,1}-bar x {simclr,same-song} = 6
# train+viz runs sequentially (2-bar and 4-bar first since they matter most,
# 1-bar last). Outputs land in
#   contrastive/<dataset>_<bars>bar_<task>/
#
#   sbatch contrastive_grid.sbatch
#
#SBATCH --job-name=pg_cgrid
#SBATCH --account=nsfmlw2026
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --array=0-3
#SBATCH --output=/scratch/clabian2/URPattern-Dataset/code/slurm/logs/cgrid_%A_%a.out
#SBATCH --error=/scratch/clabian2/URPattern-Dataset/code/slurm/logs/cgrid_%A_%a.out

set -euo pipefail
export PYTHONUNBUFFERED=1

DATASETS=(cocopops essen nottingham)
DATASET="${DATASETS[$SLURM_ARRAY_TASK_ID]}"
PY=/scratch/clabian2/conda-envs/ramodel/bin/python3
CODE=/scratch/clabian2/URPattern-Dataset/code

echo "=== host=$(hostname) task=${SLURM_ARRAY_TASK_ID} dataset=${DATASET} start=$(date) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
cd "$CODE"

BARS_LIST="${BARS_LIST:-2 4 1}"
for BARS in $BARS_LIST; do
    for TASK in simclr same-song; do
        echo "--- train_contrastive ${DATASET} ${TASK} ${BARS}-bar ---"
        srun "$PY" train_contrastive.py \
            --dataset "$DATASET" \
            --task "$TASK" \
            --chunk-bars "$BARS" \
            --num-train 3000 \
            --num-test 800 \
            --epochs 30 \
            --batch-size 256

        echo "--- viz_contrastive ${DATASET} ${TASK} ${BARS}-bar ---"
        srun "$PY" viz_contrastive.py \
            --dataset "$DATASET" \
            --task "$TASK" \
            --chunk-bars "$BARS" \
            --seed 0
    done
done

echo "=== done ${DATASET} end=$(date) ==="
