#!/bin/bash
#SBATCH --job-name=cl_tw_relevant
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_timewin_relevant_%j.log
#
# timewin_v2's recipe + dataset-relevance filtering (--datasets relevant),
# combining the two independently-tested levers that each helped on the
# note-count window axis onto the time-window axis instead. No new code --
# both flags already exist, just never combined with window-unit=time.

set -euo pipefail
module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16

OUT=~/contrastive/runs/40songs_timewin_relevant
mkdir -p "$OUT"

python ~/contrastive/train_contrastive.py \
    --out-dir "$OUT" \
    --epochs 25 --batch-size 128 --num-workers 4 --max-songs-per-dataset 40 \
    --backbone-lr-scale 0.3 --hard-negatives --pool attention \
    --window-unit time --datasets relevant \
    --save-every-n-epochs 5
