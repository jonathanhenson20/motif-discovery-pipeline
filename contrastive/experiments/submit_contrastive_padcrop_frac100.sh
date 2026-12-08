#!/bin/bash
#SBATCH --job-name=cl_padcrop_100
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_padcrop_frac100_%j.log
#
# note_pad_fraction=1.0: pad_n = floor(n*1.0) = n exactly -- a window pads
# with as many notes as it itself contains, on each side (e.g. a 7-note
# window pads 7 notes each side, 21 notes total in the combined region).
# Same isolated recipe as padcrop_isolated/padcrop_frac025 (full 9 datasets,
# flat (2..9) sampling, nothing else changed) -- completes the fraction
# sweep: 0.0 (notewin_v2) -> 0.25 -> 0.5 (padcrop_isolated) -> 1.0 (this run).

set -euo pipefail
module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16

OUT=~/contrastive/runs/40songs_padcrop_frac100
mkdir -p "$OUT"

python ~/contrastive/train_contrastive.py \
    --out-dir "$OUT" \
    --epochs 25 --batch-size 128 --num-workers 4 --max-songs-per-dataset 40 \
    --backbone-lr-scale 0.3 --hard-negatives --pool attention \
    --window-unit notes \
    --note-pad-fraction 1.0 --note-pad-mode transform_crop \
    --save-every-n-epochs 5
