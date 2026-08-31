#!/bin/bash
#SBATCH --job-name=add_1bar
#SBATCH --partition=gpu
#SBATCH --account=nsfmlw2026
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/home/jhenson3/transformations/add_1bar_%j.out
#SBATCH --error=/home/jhenson3/transformations/add_1bar_%j.err

set -e
module load gcc

VENV=/home/jhenson3/RAModel/.venv/bin/python
DATASETS=/scratch/jhenson3/datasets/processed_jsonl_files
PRETRAIN=~/runs/graph_edge_pretrain/epoch39-step107839-val_loss2.7500.ckpt
CONTRASTIVE=~/runs/contrastive_melody/encoder_contrastive.ckpt
SNIPPETS=~/transformations/snippets
RESULTS=~/transformations/results
SCRIPTS=~/transformations

# ---------------------------------------------------------------------------
# 1. Generate 1-bar snippets (same datasets as existing runs)
# ---------------------------------------------------------------------------
echo "=== Generating 1-bar snippets ==="
rm -rf $SNIPPETS/1bar_slide
mkdir -p $RESULTS/1bar_slide $RESULTS/contrastive/1bar_slide

$VENV $SCRIPTS/generate_bar_snippets.py \
    --inputs $DATASETS/bachchorales_processed.jsonl \
             $DATASETS/barbershop_processed.jsonl \
             $DATASETS/bimmuda_processed.jsonl \
             $DATASETS/cmad_processed.jsonl \
             $DATASETS/melodyhub_processed.jsonl \
             $DATASETS/pop909cl_processed.jsonl \
             $DATASETS/urmp_processed.jsonl \
    --output_dir $SNIPPETS \
    --bar_len 1 \
    --max_per_file 3 \
    --sliding \
    --seed 42

echo "1-bar snippets: $(ls $SNIPPETS/1bar_slide/ | wc -l) files"

# ---------------------------------------------------------------------------
# 2. Pretrain inference
# ---------------------------------------------------------------------------
echo "=== Pretrain inference: 1-bar ==="
$VENV $SCRIPTS/run_inference.py \
    --checkpoint $PRETRAIN \
    --snippets_dir $SNIPPETS/1bar_slide \
    --output_dir $RESULTS/1bar_slide \
    --bar_len 1 --no_umap

# ---------------------------------------------------------------------------
# 3. Contrastive inference
# ---------------------------------------------------------------------------
echo "=== Contrastive inference: 1-bar ==="
$VENV $SCRIPTS/run_inference.py \
    --checkpoint $CONTRASTIVE \
    --snippets_dir $SNIPPETS/1bar_slide \
    --output_dir $RESULTS/contrastive/1bar_slide \
    --bar_len 1 --no_umap

echo "=== Done. Results in $RESULTS/1bar_slide and $RESULTS/contrastive/1bar_slide ==="
