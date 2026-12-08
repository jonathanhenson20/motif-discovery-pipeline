#!/bin/bash
#SBATCH --job-name=cl_allvoices
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_allvoices_%j.log
#
# 2026-10-27: cleaner isolation of keep-all-voices than restricting to the
# 5-dataset polyphonic pool (see submit_contrastive_polyphonic_diatonic.sh --
# that run changed voices, diatonic transforms, AND dataset-pool size all at
# once vs. weighted_padcrop, and lost on every discovery/retrieval metric,
# confounded three ways). --keep-all-voices is a documented no-op on
# datasets that are already single-part in raw form (see POLYPHONIC_DATASETS
# in train_contrastive.py), so running it against the FULL default 9-dataset
# list (no --datasets flag) keeps the training pool identical to
# weighted_padcrop's -- only bachchorales/barbershop/cmad/
# pop909_official_train/urmp actually change behavior (all real voices kept
# instead of melody-extracted); the other 4 are unaffected. Otherwise
# IDENTICAL to weighted_padcrop's recipe (note-count windows, frequency-
# weighted draw, 50%-fraction transform-crop padding) -- still no
# --diatonic-only here, so this isolates keep-all-voices alone.

set -euo pipefail
module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
export PYTHONUNBUFFERED=1

OUT=~/contrastive/runs/40songs_allvoices
mkdir -p "$OUT"

python ~/contrastive/train_contrastive.py \
    --out-dir "$OUT" \
    --epochs 25 --batch-size 128 --num-workers 4 --max-songs-per-dataset 40 \
    --backbone-lr-scale 0.3 --hard-negatives --pool attention \
    --window-unit notes --n-notes-weighted \
    --note-pad-fraction 0.5 --note-pad-mode transform_crop \
    --keep-all-voices \
    --save-every-n-epochs 5
