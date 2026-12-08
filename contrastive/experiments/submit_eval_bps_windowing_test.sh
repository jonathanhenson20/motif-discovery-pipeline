#!/bin/bash
#SBATCH --job-name=eval_bps_win
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_eval_bps_win_%j.log
#
# Exploratory test (2026-10-27): discover_ours.py's embed() call always
# hardcoded "per_window" (isolated tiny graph per window, zero piece-wide
# context) even though ENC_ENCODINGS was declared and get_embeddings_whole_
# piece() already existed and is directly compatible (confirmed: it just
# needs the same (tag, snippet) windows list already built by
# make_windows_no_voice_splice). Fixed to actually read ENC_ENCODINGS, and
# added ENC_STEP to make window stride independently configurable (sliding/
# overlapping windows). Scoped to tismir + v28 only (not the full 5-
# checkpoint sweep) -- "just to see" before committing to a full BPS rerun.
#
# Three variants, each in its own output dir so none overwrite each other or
# the existing baseline (results/discovery_bps/{tismir,v28}, already run):
#   whole_piece: ENC_ENCODINGS=whole_piece, default step (non-overlapping)
#   sliding:     per_window (default), ENC_STEP=2 (5-note windows, stride 2 --
#                3 of each window's 5 notes overlap with the next window)

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle

cd "$EVAL_ROOT/code"

BPS_ALL32_SPACE=$(python3 -c "print(' '.join(f'BPS-{i:02d}' for i in range(1,33)))")

echo "=== whole-piece encoding (BPS, tismir+v28) ==="
export ENC_ENCODINGS=whole_piece
export DISC_OUT_DIR=results/discovery_bps_wholepiece
ENC_CKPTS=tismir,v28 python discover_ours.py $BPS_ALL32_SPACE
unset ENC_ENCODINGS

echo
echo "=== sliding windows, stride=2 on 5-note windows (BPS, tismir+v28) ==="
export ENC_STEP=2
export DISC_OUT_DIR=results/discovery_bps_sliding
ENC_CKPTS=tismir,v28 python discover_ours.py $BPS_ALL32_SPACE
unset ENC_STEP

echo
echo "ALL DONE"
