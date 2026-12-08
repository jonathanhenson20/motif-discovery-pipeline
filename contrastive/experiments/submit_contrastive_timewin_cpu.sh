#!/bin/bash
#SBATCH --job-name=cl_timewin
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
# v25's CPU run (same recipe minus window-unit) logged ~1-2h total -- see
# submit_contrastive_v25_noteloss_cpu.sh's note. 8h is generous headroom.
#SBATCH --time=08:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_timewin_%j.log
#
# Mentor's 2026-10 meeting ask (highest priority): allow multiple window
# LENGTHS during contrastive training instead of one fixed size, so the
# encoder isn't only ever trained on one scale. New dataset.py mode
# window_unit="time": each window's span is drawn continuous-uniform between
# --time-min-beats (1 beat) and --time-max-bars (2 bars, scaled per-song),
# extended past the drawn boundary if it would otherwise fall under
# --time-min-notes (3) notes. Same v24/v19 recipe (attention pool, hard
# negatives, 40-song cap) on the TISMIR backbone (train_contrastive.py's
# hardcoded default CKPT_PATH), so the only variable vs. v24 is the
# window-construction axis -- a clean A/B.
#
# NOTE: v24/v25's old --exclude-transforms list (di_pa ci_pa fr_seq
# fr_single rt_ra pr ci) is GONE as of the 2026-08-30 "harder augmentation
# pool" rewrite (dataset.py's TRANSFORMS block above _beat_strength) --
# those transforms were replaced wholesale with a smaller, harder pool
# (contour_scale/imeta_contour/elaboration/contraction/etc), so the old
# exclusion list doesn't map onto anything in the current pool and the first
# submission attempt (31431134) crashed on argparse validation. Dropped the
# flag entirely rather than guessing a new equivalent list -- current full
# pool: identity, sp_pt, ci, r, rt_aug, rt_dim, elaboration, contraction,
# contour_scale, imeta_contour, imeta_rhythm.
#
# Does NOT include --note-loss-weight (that's v25's separate Stage B
# addition, unrelated to this axis) -- add it in a follow-up run if you want
# the two combined, rather than conflating two independent changes in one run.
#
# Runs on `standard` (CPU) rather than `gpu` because all three A100 nodes are
# routinely held by multi-day jobs (see v25's script for the measured wait),
# and this model is small enough that CPU finishes in ~1-2h anyway.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16

OUT=~/contrastive/runs/40songs_timewin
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
    --window-unit time \
    --save-every-n-epochs 5
