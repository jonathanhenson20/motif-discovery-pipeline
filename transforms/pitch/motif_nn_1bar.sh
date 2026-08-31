#!/bin/bash
#SBATCH --job-name=motif_nn_1bar
#SBATCH --partition=gpu
#SBATCH --account=nsfmlw2026
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/home/jhenson3/transformations/motif_nn_1bar_%j.out
#SBATCH --error=/home/jhenson3/transformations/motif_nn_1bar_%j.err

set -e
module load gcc

VENV=/home/jhenson3/RAModel/.venv/bin/python
RESULTS=~/transformations/results
SNIPPETS=~/transformations/snippets/1bar_slide

echo "=== Motif avg eval: 1-bar ==="
mkdir -p $RESULTS/motif_avg/1bar
$VENV ~/transformations/motif_avg_eval.py \
    --pretrain_dir    $RESULTS/1bar_slide \
    --contrastive_dir $RESULTS/contrastive/1bar_slide \
    --snippets_dir    $SNIPPETS \
    --output_dir      $RESULTS/motif_avg/1bar

echo "=== Nearest neighbor: 1-bar (contrastive) ==="
mkdir -p $RESULTS/nearest_neighbor/1bar
$VENV ~/transformations/nearest_neighbor.py \
    --results_dir $RESULTS/contrastive/1bar_slide \
    --output_dir  $RESULTS/nearest_neighbor/1bar \
    --query_songs bachchorales__BC001 bachchorales__BC002 pop909cl__001 \
    --top_k 5

echo "=== Nearest neighbor: 1-bar (pretrain) ==="
mkdir -p $RESULTS/nearest_neighbor/1bar_pretrain
$VENV ~/transformations/nearest_neighbor.py \
    --results_dir $RESULTS/1bar_slide \
    --output_dir  $RESULTS/nearest_neighbor/1bar_pretrain \
    --query_songs bachchorales__BC001 bachchorales__BC002 pop909cl__001 \
    --top_k 5

echo "=== Done ==="
