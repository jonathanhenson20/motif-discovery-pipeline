#!/bin/bash
#SBATCH --job-name=cl_poly_dia
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_poly_dia_%j.log
#
# 2026-10-26: jobs 31489127 (32G) and 31489128 (64G, different physical
# nodes: bhc0031 vs bhc0161) both died with the IDENTICAL byte-for-byte
# truncated traceback, cut off right as trainer.fit() started, before
# epoch 0's first step -- same crash regardless of memory or node rules out
# both OOM and a bad-node fluke. This is a real, deterministic bug; the
# actual exception text never made it to the log because Python buffers
# stdout when it isn't a TTY, and whatever killed the process did so before
# that buffer got flushed. PYTHONUNBUFFERED=1 forces every print/exception
# to disk immediately so the next run's log actually shows the real error.
#
# First run of the 2026-10-25/26 mentor-directed architecture change:
# polyphonic input (--keep-all-voices --datasets polyphonic, never melody-
# extracted, all real voices kept) + diatonic-only transforms
# (--diatonic-only: sp_pt/ci -> pa_tt/di, off-scale-gated; elaboration/
# contour_scale/imeta_contour/imeta_rhythm/jitter layer scale-snapped;
# windows with no detected key dropped -- confirmed negligible data loss).
#
# Otherwise IDENTICAL to weighted_padcrop (our strongest established
# checkpoint: best Exact F1 in the main summary table) -- same note-count
# window axis, frequency-weighted draw, 50%-fraction transform-crop padding
# -- so this is a direct, single-variable-at-a-time comparison: does keeping
# all voices + restricting transforms to the detected key help, hurt, or do
# nothing, against the exact recipe that already won on this axis.
#
# --datasets polyphonic = bachchorales/barbershop/cmad/pop909_official_train/
# urmp (confirmed genuinely multi-voice in raw form; see POLYPHONIC_DATASETS
# in train_contrastive.py) -- 5 of the usual 9 datasets, so the training pool
# is smaller than weighted_padcrop's by construction, not a bug.
#
# Still open per the mentor conversation, deliberately NOT addressed here:
# whether to apply a drawn transform to ALL voices in a window or just one
# random voice (today's transforms apply uniformly across whatever pooled
# multi-voice content a window contains -- "apply to all tracks" by
# construction, not a deliberate per-voice design yet), and the mono+poly
# mix variant.

set -euo pipefail
module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
export PYTHONUNBUFFERED=1

OUT=~/contrastive/runs/40songs_poly_diatonic
mkdir -p "$OUT"

python ~/contrastive/train_contrastive.py \
    --out-dir "$OUT" \
    --epochs 25 --batch-size 128 --num-workers 4 --max-songs-per-dataset 40 \
    --backbone-lr-scale 0.3 --hard-negatives --pool attention \
    --window-unit notes --n-notes-weighted \
    --note-pad-fraction 0.5 --note-pad-mode transform_crop \
    --datasets polyphonic --keep-all-voices --diatonic-only \
    --save-every-n-epochs 5
