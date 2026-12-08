#!/bin/bash
#SBATCH --job-name=eval_rl_wpch
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_eval_rl_wpch_%j.log
#
# Eval for rl_h10v10_weighted_padcrop_hier (see submit_contrastive_rl_h10v10_weighted_padcrop_hier.sh).
# Discovery (26-piece + BPS) + retrieval (shared-budget and isolated, both
# datasets). Uses RL_h10v10's own config.yaml (--cfg), not tismir's --
# fine-tuning preserves the base architecture.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle

cd "$EVAL_ROOT/code"

NAME=rl_h10v10_weighted_padcrop_hier
CKPT="/home/jhenson3/contrastive/runs/$NAME/backbone_finetuned.ckpt"
CFG="$EVAL_ROOT/checkpoints/RL_h10v10/config.yaml"
BPS_ALL32=$(python3 -c "print(','.join(f'BPS-{i:02d}' for i in range(1,33)))")
BPS_ALL32_SPACE=$(python3 -c "print(' '.join(f'BPS-{i:02d}' for i in range(1,33)))")

echo "=== discovery, 26-piece ==="
export DISC_OUT_DIR=results/discovery
ENC_CKPTS=$NAME python discover_ours.py

echo
echo "=== discovery, BPS ==="
export DISC_OUT_DIR=results/discovery_bps
ENC_CKPTS=$NAME python discover_ours.py $BPS_ALL32_SPACE

echo
echo "=== retrieval, shared-budget, 26-piece ==="
python evaluate_pattern_retrieval.py \
    --checkpoint "$CKPT" --cfg "$CFG" \
    --output_dir results/retrieval/patterngraph_$NAME

echo
echo "=== retrieval, isolated, 26-piece ==="
python evaluate_pattern_retrieval.py \
    --checkpoint "$CKPT" --cfg "$CFG" --isolated \
    --output_dir results/retrieval/patterngraph_${NAME}_isolated

echo
echo "=== retrieval, shared-budget, BPS ==="
python evaluate_pattern_retrieval.py \
    --checkpoint "$CKPT" --cfg "$CFG" --pieces "$BPS_ALL32" \
    --output_dir results/retrieval/bps_patterngraph_$NAME

echo
echo "=== retrieval, isolated, BPS ==="
python evaluate_pattern_retrieval.py \
    --checkpoint "$CKPT" --cfg "$CFG" --pieces "$BPS_ALL32" --isolated \
    --output_dir results/retrieval/bps_patterngraph_${NAME}_isolated

echo
echo "ALL DONE"
