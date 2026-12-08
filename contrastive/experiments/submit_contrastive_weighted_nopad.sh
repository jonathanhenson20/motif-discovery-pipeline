#!/bin/bash
#SBATCH --job-name=cl_wt_nopad
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_weighted_nopad_%j.log
#
# Weighted note-window sampling (2026-10-13): draws window size from the
# REAL URPattern note-count frequency instead of uniform over (2..9) --
# follow-up to notewin_v2, which only showed modest gains with a flat draw.
# No padding -- isolates the weighting variable on its own.

set -euo pipefail
module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16

OUT=~/contrastive/runs/40songs_weighted_nopad
mkdir -p "$OUT"

python ~/contrastive/train_contrastive.py \
    --out-dir "$OUT" \
    --epochs 25 --batch-size 128 --num-workers 4 --max-songs-per-dataset 40 \
    --backbone-lr-scale 0.3 --hard-negatives --pool attention \
    --window-unit notes --n-notes-weighted \
    --save-every-n-epochs 5
