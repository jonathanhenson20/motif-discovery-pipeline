#!/bin/bash
#SBATCH --job-name=eval_wp_wholepc
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_eval_wp_wholepiece_%j.log
#
# Full eval for weighted_padcrop_wholepiece (registered in
# encoding_context_compare.py), self-submitted by
# submit_contrastive_weighted_padcrop_wholepiece.sh once training finishes.
# Discovery runs BOTH per_window (default -- apples-to-apples against
# weighted_padcrop, which was also trained AND evaled per_window) and
# whole_piece (matched train/eval context -- the actual hypothesis being
# tested) encoding, on both the 26-piece URPattern set and BPS. Retrieval
# (evaluate_pattern_retrieval.py) already always uses whole-piece encoding
# internally regardless of how discovery is configured (encode_ordered_notes
# builds one whole-piece graph per piece) -- no separate mode needed there.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle

cd "$EVAL_ROOT/code"

CKPT="/home/jhenson3/contrastive/runs/40songs_weighted_padcrop_wholepiece/backbone_finetuned.ckpt"
CFG="$EVAL_ROOT/checkpoints/tismir/config.yaml"
BPS_ALL32=$(python3 -c "print(','.join(f'BPS-{i:02d}' for i in range(1,33)))")
BPS_ALL32_SPACE=$(python3 -c "print(' '.join(f'BPS-{i:02d}' for i in range(1,33)))")

echo "=== discovery, per_window (default), 26-piece ==="
export DISC_OUT_DIR=results/discovery
ENC_CKPTS=weighted_padcrop_wholepiece python discover_ours.py

echo
echo "=== discovery, per_window (default), BPS ==="
export DISC_OUT_DIR=results/discovery_bps
ENC_CKPTS=weighted_padcrop_wholepiece python discover_ours.py $BPS_ALL32_SPACE

echo
echo "=== discovery, whole_piece (matched train/eval context), 26-piece ==="
export ENC_ENCODINGS=whole_piece
export DISC_OUT_DIR=results/discovery_wholepiece_matched
ENC_CKPTS=weighted_padcrop_wholepiece python discover_ours.py

echo
echo "=== discovery, whole_piece (matched train/eval context), BPS ==="
export DISC_OUT_DIR=results/discovery_bps_wholepiece_matched
ENC_CKPTS=weighted_padcrop_wholepiece python discover_ours.py $BPS_ALL32_SPACE
unset ENC_ENCODINGS

echo
echo "=== retrieval, shared-budget, 26-piece ==="
python evaluate_pattern_retrieval.py \
    --checkpoint "$CKPT" --cfg "$CFG" \
    --output_dir results/retrieval/patterngraph_weighted_padcrop_wholepiece

echo
echo "=== retrieval, isolated, 26-piece ==="
python evaluate_pattern_retrieval.py \
    --checkpoint "$CKPT" --cfg "$CFG" --isolated \
    --output_dir results/retrieval/patterngraph_weighted_padcrop_wholepiece_isolated

echo
echo "=== retrieval, shared-budget, BPS ==="
python evaluate_pattern_retrieval.py \
    --checkpoint "$CKPT" --cfg "$CFG" --pieces "$BPS_ALL32" \
    --output_dir results/retrieval/bps_patterngraph_weighted_padcrop_wholepiece

echo
echo "=== retrieval, isolated, BPS ==="
python evaluate_pattern_retrieval.py \
    --checkpoint "$CKPT" --cfg "$CFG" --pieces "$BPS_ALL32" --isolated \
    --output_dir results/retrieval/bps_patterngraph_weighted_padcrop_wholepiece_isolated

echo
echo "ALL DONE"
