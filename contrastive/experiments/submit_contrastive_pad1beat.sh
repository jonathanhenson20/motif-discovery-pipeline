#!/bin/bash
#SBATCH --job-name=cl_pad1beat
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_pad1beat_%j.log
#
# Padding "Version A": does giving the backbone +/-1 beat of real,
# untransformed context around each window change anything, under the
# CURRENT standard recipe (hard negatives, attention pool, backbone-lr-scale
# 0.3, 40-song cap, TISMIR backbone) -- directly comparable to v25/v28,
# unlike the old v10 probe which used a FROZEN backbone (--backbone-lr-scale
# 0.0) with no hard negatives/attention pooling and was only evaluated on 4
# pieces with an old metric (ARI/Gap). This is the same question, asked
# properly: full 26-piece Est/Occ/3L + retrieval, same recipe as everything
# else in this comparison.
#
# window-unit left at the default "bars" (chunk-bars=1, matching v10's base)
# since pad_beats/pad_bars are only supported there -- see train_contrastive.py.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16

OUT=~/contrastive/runs/40songs_pad1beat
mkdir -p "$OUT"

python ~/contrastive/train_contrastive.py \
    --out-dir "$OUT" \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.3 \
    --hard-negatives \
    --pool attention \
    --pad-beats 1.0 \
    --save-every-n-epochs 5
