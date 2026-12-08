#!/bin/bash
#SBATCH --job-name=eval_rl
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_eval_rl_h10v10_%j.log
#
# 2026-11-12: first real eval of mentor's new RL_h10v10 backbone (REINFORCE
# edge selection, h10/v10 windows -- registered as "rl_h10v10" in
# encoding_context_compare.py, using its OWN config.yaml, not TISMIR_CFG --
# see that file's comment). This is the raw pretrained backbone, no
# contrastive fine-tuning of ours on top yet -- same basis as comparing
# "PatternGraph before CL" (tismir) in all_results_summary.csv. Discovery +
# retrieval (shared-budget and isolated), both 26-piece URPattern and BPS,
# so it slots directly into the existing CSVs/comparisons.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle

cd "$EVAL_ROOT/code"

CFG="$EVAL_ROOT/checkpoints/RL_h10v10/config.yaml"
CKPT="$EVAL_ROOT/checkpoints/RL_h10v10/epoch67-step695000-val_loss2.1732.ckpt"
BPS_ALL32=$(python3 -c "print(','.join(f'BPS-{i:02d}' for i in range(1,33)))")
BPS_ALL32_SPACE=$(python3 -c "print(' '.join(f'BPS-{i:02d}' for i in range(1,33)))")

echo "=== discovery, 26-piece ==="
export DISC_OUT_DIR=results/discovery
ENC_CKPTS=rl_h10v10 python discover_ours.py

echo
echo "=== discovery, BPS ==="
export DISC_OUT_DIR=results/discovery_bps
ENC_CKPTS=rl_h10v10 python discover_ours.py $BPS_ALL32_SPACE

echo
echo "=== retrieval, shared-budget, 26-piece ==="
python evaluate_pattern_retrieval.py \
    --checkpoint "$CKPT" --cfg "$CFG" \
    --output_dir results/retrieval/patterngraph_rl_h10v10

echo
echo "=== retrieval, isolated, 26-piece ==="
python evaluate_pattern_retrieval.py \
    --checkpoint "$CKPT" --cfg "$CFG" --isolated \
    --output_dir results/retrieval/patterngraph_rl_h10v10_isolated

echo
echo "=== retrieval, shared-budget, BPS ==="
python evaluate_pattern_retrieval.py \
    --checkpoint "$CKPT" --cfg "$CFG" --pieces "$BPS_ALL32" \
    --output_dir results/retrieval/bps_patterngraph_rl_h10v10

echo
echo "=== retrieval, isolated, BPS ==="
python evaluate_pattern_retrieval.py \
    --checkpoint "$CKPT" --cfg "$CFG" --pieces "$BPS_ALL32" --isolated \
    --output_dir results/retrieval/bps_patterngraph_rl_h10v10_isolated

echo
echo "ALL DONE"
