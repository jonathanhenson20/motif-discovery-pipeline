#!/bin/bash
#SBATCH --job-name=cl_wt_padcrop
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_weighted_padcrop_%j.log
#
# Weighted note-window sampling + note-count-proportional padding,
# 'transform_crop' mode: the FULL padded region (core + pad) is transformed
# as one unit, then re-cropped back to core-size by TIME BOUNDARY -- the
# padding is the SAME augmented passage the core came from, not real/
# untransformed context. Direct comparison against padreal (identical
# recipe otherwise) to see whether transformed-vs-real padding matters.

set -euo pipefail
module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16

OUT=~/contrastive/runs/40songs_weighted_padcrop
mkdir -p "$OUT"

python ~/contrastive/train_contrastive.py \
    --out-dir "$OUT" \
    --epochs 25 --batch-size 128 --num-workers 4 --max-songs-per-dataset 40 \
    --backbone-lr-scale 0.3 --hard-negatives --pool attention \
    --window-unit notes --n-notes-weighted \
    --note-pad-fraction 0.5 --note-pad-mode transform_crop \
    --save-every-n-epochs 5
