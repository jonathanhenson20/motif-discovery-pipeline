#!/bin/bash
#SBATCH --job-name=cl_padcrop_025
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_padcrop_frac025_%j.log
#
# Lighter-touch pad_crop: note_pad_fraction 0.5 -> 0.25 (a 7-note window now
# pads 1 note each side instead of 3). Same isolated recipe as
# padcrop_isolated (full 9 datasets, flat (2..9) sampling, nothing else
# changed) -- gives a clean 3-point fraction sweep: 0.0 (notewin_v2, Occ-F
# 0.320) -> 0.25 (this run) -> 0.5 (padcrop_isolated). Retrieval (Exact/
# Note/Onset F1) is the metric that actually matters here, not Occ-F.

set -euo pipefail
module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16

OUT=~/contrastive/runs/40songs_padcrop_frac025
mkdir -p "$OUT"

python ~/contrastive/train_contrastive.py \
    --out-dir "$OUT" \
    --epochs 25 --batch-size 128 --num-workers 4 --max-songs-per-dataset 40 \
    --backbone-lr-scale 0.3 --hard-negatives --pool attention \
    --window-unit notes \
    --note-pad-fraction 0.25 --note-pad-mode transform_crop \
    --save-every-n-epochs 5
