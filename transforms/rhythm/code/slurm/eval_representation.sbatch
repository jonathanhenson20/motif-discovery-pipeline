#!/bin/bash
# Quantitative representation evaluation: transform preservation + within/between
# song separability, baseline vs contrastive. Array over datasets; each task
# loops bars x tasks. Needs refreshed features AND proj_head.pt, so submit with a
# dependency on the extraction and contrastive grids.
#
#   sbatch eval_representation.sbatch
#
#SBATCH --job-name=pg_eval
#SBATCH --account=nsfmlw2026
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --array=0-3
#SBATCH --output=/scratch/clabian2/URPattern-Dataset/code/slurm/logs/eval_%A_%a.out
#SBATCH --error=/scratch/clabian2/URPattern-Dataset/code/slurm/logs/eval_%A_%a.out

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
        echo "--- eval_representation ${DATASET} ${BARS}-bar ${TASK} ---"
        srun "$PY" eval_representation.py \
            --dataset "$DATASET" \
            --chunk-bars "$BARS" \
            --task "$TASK" \
            --device cuda \
            --seed 0
    done
done

echo "=== done ${DATASET} end=$(date) ==="
