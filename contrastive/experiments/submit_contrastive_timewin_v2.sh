#!/bin/bash
#SBATCH --job-name=cl_timewin_v2
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_timewin_v2_%j.log
#
# Retrain of v28 (variable TIME-span windows) with the 2026-10-13 fixes to
# extract_time_windows(), same recipe otherwise (attention pool, hard
# negatives, 40-song cap, TISMIR backbone) -- isolates whether the fixes
# themselves move the numbers, not a new axis:
#   - rest-fraction filter (new): rejects windows whose floor-extension
#     crossed a silent passage. Confirmed this eliminated the v28 bug where
#     windows could reach 262 beats (vs. an intended ~2-bar ceiling).
#   - min_notes floor 3->2, max_bars ceiling 2->3 (both now the function's
#     defaults, no extra flags needed): calibrated against real URPattern
#     occurrences (8.0% have <3 notes, 5.9% span >2 bars at the old values).
#
# Not yet named vNN -- v26/v27/v28 already taken, this hasn't been assigned
# a real version number yet. Rename alongside its results once decided.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16

OUT=~/contrastive/runs/40songs_timewin_v2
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
