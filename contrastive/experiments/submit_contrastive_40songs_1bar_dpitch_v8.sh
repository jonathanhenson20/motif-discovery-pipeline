#!/bin/bash
#SBATCH --job-name=cl_40songs_1bar_dpitch_v8
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_40songs_1bar_dpitch_v8_%j.log
#
# v8: identical to v5 except backbone-lr-scale=0.3 instead of 0.1 -- a
# midpoint between v5's near-frozen (0.1) and v4's fully-unfrozen (1.0), to
# see whether the Debussy discriminability cost scales smoothly with how much
# the backbone is allowed to move, or whether it's more of a cliff (fine at
# 0.1, fine at 0.3, only breaks at 1.0) vs. a gradient.

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/40songs_1bar_dpitch_v8
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/40songs_1bar_dpitch_v8 \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.3
