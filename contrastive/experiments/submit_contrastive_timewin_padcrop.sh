#!/bin/bash
#SBATCH --job-name=cl_tw_padcrop
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_timewin_padcrop_%j.log
#
# timewin_v2's recipe + note-proportional padding, 'transform_crop' mode
# (fraction 0.5) -- the padding mode that's consistently beaten both 'real'
# and no-padding on the note-count axis, now tested on the time-window axis
# for the first time.

set -euo pipefail
module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16

OUT=~/contrastive/runs/40songs_timewin_padcrop
mkdir -p "$OUT"

python ~/contrastive/train_contrastive.py \
    --out-dir "$OUT" \
    --epochs 25 --batch-size 128 --num-workers 4 --max-songs-per-dataset 40 \
    --backbone-lr-scale 0.3 --hard-negatives --pool attention \
    --window-unit time --note-pad-fraction 0.5 --note-pad-mode transform_crop \
    --save-every-n-epochs 5
