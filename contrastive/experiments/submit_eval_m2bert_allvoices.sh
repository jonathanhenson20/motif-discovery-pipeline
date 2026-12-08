#!/bin/bash
#SBATCH --job-name=eval_m2b_av
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs_m2bert/slurm_eval_m2b_av_%j.log
#
# Eval for m2bert_allvoices (see submit_contrastive_m2bert_allvoices.sh).
# Discovery (26-piece + BPS) + retrieval (shared-budget and isolated, both
# datasets) -- same structure as every rl_h10v10_* eval script.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle
export URPATTERN_BASE="$EVAL_ROOT/dataset/URPattern-Dataset/Annotated"

cd "$EVAL_ROOT/code"

CKPT=/home/jhenson3/contrastive/runs_m2bert_allvoices/backbone_finetuned.ckpt
BPS_ALL32=$(python3 -c "print(','.join(f'BPS-{i:02d}' for i in range(1,33)))")
BPS_ALL32_SPACE=$(python3 -c "print(' '.join(f'BPS-{i:02d}' for i in range(1,33)))")

echo "=== discovery, 26-piece ==="
export M2B_CKPT="$CKPT"
export M2B_OUT_DIR="$EVAL_ROOT/code/results/discovery/m2bert_allvoices"
export M2B_LABEL=m2bert_allvoices
mkdir -p "$M2B_OUT_DIR"
python baseline_m2bert.py

echo
echo "=== discovery, BPS ==="
export M2B_OUT_DIR="$EVAL_ROOT/code/results/discovery_bps/m2bert_allvoices"
mkdir -p "$M2B_OUT_DIR"
python baseline_m2bert.py $BPS_ALL32_SPACE

echo
echo "=== retrieval, shared-budget, 26-piece ==="
python compare_pattern_retrieval_baselines.py --encoder m2bert \
    --checkpoint "$CKPT" \
    --output_dir results/retrieval/m2bert_allvoices

echo
echo "=== retrieval, isolated, 26-piece ==="
python compare_pattern_retrieval_baselines.py --encoder m2bert \
    --checkpoint "$CKPT" --isolated \
    --output_dir results/retrieval/m2bert_allvoices_isolated

echo
echo "=== retrieval, shared-budget, BPS ==="
python compare_pattern_retrieval_baselines.py --encoder m2bert \
    --checkpoint "$CKPT" --pieces "$BPS_ALL32" \
    --output_dir results/retrieval/bps_m2bert_allvoices

echo
echo "=== retrieval, isolated, BPS ==="
python compare_pattern_retrieval_baselines.py --encoder m2bert \
    --checkpoint "$CKPT" --pieces "$BPS_ALL32" --isolated \
    --output_dir results/retrieval/bps_m2bert_allvoices_isolated

echo
echo "ALL DONE"
