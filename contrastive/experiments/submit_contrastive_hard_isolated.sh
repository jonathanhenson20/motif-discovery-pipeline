#!/bin/bash
#SBATCH --job-name=cl_hard_iso
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_hard_isolated_%j.log
#
# Harder augmentations (--augment-intensity hard), isolated: same base
# recipe as notewin_v2/padcrop_isolated (full 9 datasets, flat (2..9)
# sampling, NO padding) -- only the transform-intensity parameters change.
# See train_contrastive.py's --augment-intensity help for the full list of
# escalated values (contour_scale, imeta_contour, imeta_rhythm, elaboration,
# contraction, rt_aug/rt_dim, both jitter layers).
#
# Tested alone first (not combined with pad_crop yet) to see its own effect
# cleanly before stacking it with the one lever that's actually moved
# numbers so far.

set -euo pipefail
module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16

OUT=~/contrastive/runs/40songs_hard_isolated
mkdir -p "$OUT"

python ~/contrastive/train_contrastive.py \
    --out-dir "$OUT" \
    --epochs 25 --batch-size 128 --num-workers 4 --max-songs-per-dataset 40 \
    --backbone-lr-scale 0.3 --hard-negatives --pool attention \
    --window-unit notes --augment-intensity hard \
    --save-every-n-epochs 5
