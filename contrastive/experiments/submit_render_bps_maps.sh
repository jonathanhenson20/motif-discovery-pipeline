#!/bin/bash
#SBATCH --job-name=render_bps_maps
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_render_bps_maps_%j.log
#
# Pattern maps (ground truth vs discovered patterns, one row-group per
# method) for BPS, for: MoEmb before/after CL (fold-0, held-out BPS-01..07
# only -- will show "no result for this piece" for BPS-08..32, which is
# correct/expected, not a bug), PatternGraph tismir, PatternGraph v28, and
# M2BERT frozen (all 32 pieces). No --pieces override -- render_pattern_maps.py
# defaults to the union of every piece appearing across the provided method
# files, which is all 32 BPS pieces here. Doubles as the visual check on the
# M2BERT-BPS numbers looking too low (Occ-F 0.006, 2/32 nonzero) -- these PNGs
# will show directly whether M2BERT's discovered boxes land anywhere near the
# ground-truth boxes or are scattered nonsense.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle

cd "$EVAL_ROOT/code"

# M2BERT-BPS numbers (Occ-F 0.006, 2/32 nonzero) looked too low -- a direct
# tokenizer-level check ruled out a MIDI-conversion/note-loss bug (event
# counts match the true note counts exactly on BPS-01/09/20). The real
# suspect: submit_eval_bps_baselines.sh never set M2B_NOTES, so that run used
# the current default of 1-note windows, while the existing 26-piece
# m2bert_frozen comparison number likely used 5 (per this script's own
# docstring: "ours 5-note windows"). Rerunning here with M2B_NOTES=5 for an
# apples-to-apples comparison -- written to SEPARATE output dirs so the
# original 1-note run isn't overwritten.
echo "=== M2BERT frozen, discovery (BPS, 32 pieces, 5-note windows) ==="
export URPATTERN_BASE="$EVAL_ROOT/dataset/URPattern-Dataset/Annotated"
export M2B_CKPT=/scratch/jhenson3/baselines/m2bert_ckpt/model_best.ckpt
export M2B_NOTES=5
export M2B_OUT_DIR="$EVAL_ROOT/code/results/discovery_bps_5note/m2bert_frozen"
export M2B_LABEL=m2bert_frozen_5note
mkdir -p "$M2B_OUT_DIR"
python baseline_m2bert.py $(python3 -c "print(' '.join(f'BPS-{i:02d}' for i in range(1,33)))")
unset M2B_NOTES
# No retrieval rerun: compare_pattern_retrieval_baselines.py's M2BERT path
# builds query-duration-sized candidate spans, not fixed N-note windows --
# it never reads M2B_NOTES, so bps_m2bert_frozen's existing retrieval result
# already covers this; rerunning it would just duplicate that output.

cd "$EVAL_ROOT"

python code/render_pattern_maps.py discovery \
    --out-dir maps/discovery_bps \
    --methods \
      "MoEmb (frozen)=results/discovery_bps_fold0/moemb/discovery_patterns.json" \
      "MoEmb (after CL)=results/discovery_bps_fold0/moemb_cl/discovery_patterns.json" \
      "PatternGraph tismir=results/discovery_bps/tismir/discovery_patterns.json" \
      "PatternGraph v28=results/discovery_bps/v28/discovery_patterns.json" \
      "M2BERT frozen=results/discovery_bps/m2bert_frozen/discovery_patterns.json" \
      "M2BERT frozen (5-note)=results/discovery_bps_5note/m2bert_frozen/discovery_patterns.json"

echo "wrote PNGs to $EVAL_ROOT/maps/discovery_bps/"
