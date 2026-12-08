#!/bin/bash
#SBATCH --job-name=cl_tw_weighted
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_timewin_weighted_%j.log
#
# timewin_v2's recipe + frequency-weighted span draw (--time-weighted,
# 2026-10-19): replaces the flat uniform span draw with one matching the
# real URPattern occurrence-span histogram, widened out to 32 beats since
# weighting keeps that tail appropriately rare. Same base recipe as
# timewin_v2 otherwise (full 9 datasets, TISMIR backbone, hard negatives,
# attention pool) -- isolates the weighting variable alone.

set -euo pipefail
module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16

OUT=~/contrastive/runs/40songs_timewin_weighted
mkdir -p "$OUT"

python ~/contrastive/train_contrastive.py \
    --out-dir "$OUT" \
    --epochs 25 --batch-size 128 --num-workers 4 --max-songs-per-dataset 40 \
    --backbone-lr-scale 0.3 --hard-negatives --pool attention \
    --window-unit time --time-weighted \
    --save-every-n-epochs 5
