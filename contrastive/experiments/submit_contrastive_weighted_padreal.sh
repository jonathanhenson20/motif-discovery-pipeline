#!/bin/bash
#SBATCH --job-name=cl_wt_padreal
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_weighted_padreal_%j.log
#
# Weighted note-window sampling + note-count-proportional padding, 'real'
# mode: padding notes stay untransformed (same philosophy as --pad-beats/
# --pad-bars), only the core window gets the drawn transform. Pad fraction
# 0.5 -- a 7-note window pads 3 notes on each side.

set -euo pipefail
module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16

OUT=~/contrastive/runs/40songs_weighted_padreal
mkdir -p "$OUT"

python ~/contrastive/train_contrastive.py \
    --out-dir "$OUT" \
    --epochs 25 --batch-size 128 --num-workers 4 --max-songs-per-dataset 40 \
    --backbone-lr-scale 0.3 --hard-negatives --pool attention \
    --window-unit notes --n-notes-weighted \
    --note-pad-fraction 0.5 --note-pad-mode real \
    --save-every-n-epochs 5
