#!/bin/bash
#SBATCH --job-name=eval_poly_dia
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_eval_poly_dia_%j.log
#
# Discovery + retrieval (shared-budget and isolated) for the new
# polyphonic+diatonic checkpoint (40songs_poly_diatonic/backbone_finetuned.ckpt,
# job 31489137, completed clean -- 25/25 epochs, val_loss ~1.00-1.03),
# registered as "poly_diatonic" in encoding_context_compare.py. Same recipe
# as weighted_padcrop (note-count windows, frequency-weighted draw,
# transform-crop padding) except --keep-all-voices --diatonic-only on
# 5 of 9 datasets -- the direct single-variable comparison point.
#
# evaluate_pattern_retrieval.py (not compare_pattern_retrieval.py) is the
# right script -- it's the one producing the candidate_pool/Exact-Note-Onset
# P/R/F1 schema that summarize_all_results.py/make_all_maps.py expect (see
# submit_eval_v28_retrieval.sh). Checkpoint path points directly at
# ~/contrastive/runs/ rather than a scratch bundle copy, matching the
# notewin_v2/timewin_v2/weighted_*/relevant_*/timewin_* convention.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle

CKPT=/home/jhenson3/contrastive/runs/40songs_poly_diatonic/backbone_finetuned.ckpt
CFG="$EVAL_ROOT/checkpoints/tismir/config.yaml"

cd "$EVAL_ROOT/code"

echo "=== retrieval (shared-budget) ==="
python evaluate_pattern_retrieval.py \
    --checkpoint "$CKPT" \
    --cfg "$CFG" \
    --output_dir results/retrieval/patterngraph_poly_diatonic

echo "=== retrieval (isolated / single-pattern) ==="
python evaluate_pattern_retrieval.py \
    --checkpoint "$CKPT" \
    --cfg "$CFG" \
    --isolated \
    --output_dir results/retrieval/patterngraph_poly_diatonic_isolated

echo "=== discovery ==="
ENC_CKPTS=poly_diatonic python discover_ours.py
