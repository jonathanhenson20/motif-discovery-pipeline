#!/bin/bash
#SBATCH --job-name=eval_iso_base
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_eval_iso_base_%j.log
#
# "Single pattern retrieval" (2026-10-18 mentor-meeting priority #1): each
# true pattern retrieved independently with its own top-k budget, no
# cross-pattern overlap/budget competition -- new --isolated flag in
# evaluate_pattern_retrieval.py. Run first on the two baseline checkpoints
# (tismir, v25) to compare directly against their existing shared-budget
# numbers before expanding to the rest of the checkpoint set.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle

cd "$EVAL_ROOT/code"

echo "=== isolated retrieval: tismir ==="
python evaluate_pattern_retrieval.py \
    --checkpoint "$EVAL_ROOT/checkpoints/tismir/epoch37-step357826-val_loss3.4517.ckpt" \
    --cfg "$EVAL_ROOT/checkpoints/tismir/config.yaml" \
    --isolated \
    --output_dir "results/retrieval/patterngraph_tismir_isolated"

echo "=== isolated retrieval: v25 ==="
python evaluate_pattern_retrieval.py \
    --checkpoint "$EVAL_ROOT/checkpoints/v25/backbone_finetuned.ckpt" \
    --cfg "$EVAL_ROOT/checkpoints/tismir/config.yaml" \
    --isolated \
    --output_dir "results/retrieval/patterngraph_v25_isolated"
