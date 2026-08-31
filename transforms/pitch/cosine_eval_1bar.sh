#!/bin/bash
#SBATCH --job-name=cosine_1bar
#SBATCH --partition=gpu
#SBATCH --account=nsfmlw2026
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/home/jhenson3/transformations/cosine_1bar_%j.out
#SBATCH --error=/home/jhenson3/transformations/cosine_1bar_%j.err

set -e
module load gcc

VENV=/home/jhenson3/RAModel/.venv/bin/python
RESULTS=~/transformations/results
EVALS=~/transformations/results/cosine_evals

echo "=== Cosine eval: pretrain 1-bar ==="
$VENV ~/transformations/cosine_eval.py \
    --results_dir $RESULTS/1bar_slide \
    --output      $EVALS/pretrain_1bar.txt

echo "=== Cosine eval: contrastive 1-bar ==="
$VENV ~/transformations/cosine_eval.py \
    --results_dir $RESULTS/contrastive/1bar_slide \
    --output      $EVALS/contrastive_1bar.txt

echo "=== Done ==="
cat $EVALS/pretrain_1bar.txt
echo "---"
cat $EVALS/contrastive_1bar.txt
