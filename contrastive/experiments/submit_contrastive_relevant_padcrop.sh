#!/bin/bash
#SBATCH --job-name=cl_rel_padcrop
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_relevant_padcrop_%j.log
#
# Dataset-relevance ablation + note-count-proportional padding,
# 'transform_crop' mode. See submit_contrastive_relevant_nopad.sh for the
# dataset rationale and submit_contrastive_weighted_padcrop.sh for the
# padding mode.

set -euo pipefail
module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16

OUT=~/contrastive/runs/40songs_relevant_padcrop
mkdir -p "$OUT"

python ~/contrastive/train_contrastive.py \
    --out-dir "$OUT" \
    --epochs 25 --batch-size 128 --num-workers 4 --max-songs-per-dataset 40 \
    --backbone-lr-scale 0.3 --hard-negatives --pool attention \
    --window-unit notes --datasets relevant \
    --note-pad-fraction 0.5 --note-pad-mode transform_crop \
    --save-every-n-epochs 5
