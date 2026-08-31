#!/bin/bash
# Full motif-discovery pipeline for one dataset:
#   1. Extract features (1-bar, 2-bar, 4-bar) + per-node embeddings
#   2. Visualize embeddings (by transform, mode, piece)
#   3. Contrastive fine-tuning — SimCLR (4-bar) then same-song (4-bar)
#   4. Visualize contrastive before/after tSNE
#
# Submit for each dataset:
#   sbatch run_pipeline.sbatch barlow
#   sbatch run_pipeline.sbatch cocopops
#   sbatch run_pipeline.sbatch essen
#   sbatch run_pipeline.sbatch nottingham
#
#SBATCH --job-name=motif_pipeline
#SBATCH --account=nsfmlw2026
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/clabian2/URPattern-Dataset/code/slurm/logs/pipeline_%j_%x.out
#SBATCH --error=/scratch/clabian2/URPattern-Dataset/code/slurm/logs/pipeline_%j_%x.out

set -euo pipefail
export PYTHONUNBUFFERED=1

DATASET="${1:?Usage: sbatch run_pipeline.sbatch <dataset>}"
PY=/scratch/clabian2/conda-envs/ramodel/bin/python3
CODE=/scratch/clabian2/URPattern-Dataset/code

echo "=== host=$(hostname)  dataset=${DATASET}  start=$(date) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
cd "$CODE"

# ── Step 1: feature extraction at three granularities ──────────────────────
for BARS in 1 2 4; do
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

# ── Step 2: visualize embeddings ────────────────────────────────────────────
for BARS in 1 2 4; do
    echo "--- viz_features ${DATASET} ${BARS}-bar tsne ---"
    srun "$PY" viz_features.py \
        --dataset "$DATASET" \
        --chunk-bars "$BARS" \
        --method tsne \
        --seed 0
done

# ── Step 3a: contrastive fine-tuning — SimCLR (4-bar) ───────────────────────
echo "--- train_contrastive ${DATASET} simclr 4-bar ---"
srun "$PY" train_contrastive.py \
    --dataset "$DATASET" \
    --task simclr \
    --chunk-bars 4 \
    --num-train 3000 \
    --num-test 800 \
    --epochs 30 \
    --batch-size 256

srun "$PY" viz_contrastive.py \
    --dataset "$DATASET" \
    --task simclr \
    --chunk-bars 4 \
    --seed 0

# ── Step 3b: contrastive fine-tuning — same-song (4-bar) ────────────────────
echo "--- train_contrastive ${DATASET} same-song 4-bar ---"
srun "$PY" train_contrastive.py \
    --dataset "$DATASET" \
    --task same-song \
    --chunk-bars 4 \
    --num-train 3000 \
    --num-test 800 \
    --epochs 30 \
    --batch-size 256

srun "$PY" viz_contrastive.py \
    --dataset "$DATASET" \
    --task same-song \
    --chunk-bars 4 \
    --seed 0

echo "=== done ${DATASET} end=$(date) ==="
