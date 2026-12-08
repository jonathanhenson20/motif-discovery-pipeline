#!/bin/bash
#SBATCH --job-name=cl_notewin_v2
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_notewin_v2_%j.log
#
# Retrain of v26 (note-count windows) with n_notes_choices widened from
# (3,4,5,6,7) to (2,3,4,5,6,7,8,9) -- 2026-10-13, after pulling the real
# full note-count histogram: 2 notes alone is 8.0% of real URPattern
# occurrences (same floor gap as the time-window fix), and 3..9 covers
# 86.3% of real occurrences vs 3..7's 81.0%. Still a FLAT/uniform draw, not
# frequency-weighted -- if this doesn't show a real improvement, next step
# is a weighted draw, not widening further (diminishing returns past 9:
# each step buys <1% additional coverage).
#
# Same recipe as v28/timewin_v2 otherwise (attention pool, hard negatives,
# 40-song cap, TISMIR backbone) -- isolates the note-window recalibration
# as its own variable rather than conflating it with the time-window fixes.
#
# Not yet named vNN -- see timewin_v2's script for the same caveat.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16

OUT=~/contrastive/runs/40songs_notewin_v2
mkdir -p "$OUT"

python ~/contrastive/train_contrastive.py \
    --out-dir "$OUT" \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --backbone-lr-scale 0.3 \
    --hard-negatives \
    --pool attention \
    --window-unit notes \
    --save-every-n-epochs 5
