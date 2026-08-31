#!/bin/bash
#SBATCH --job-name=cl_40songs_1bar_v10_pad1bar
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_40songs_1bar_v10_pad1bar_%j.log
#
# v10 padding trial (2/3): same as v10_pad1beat but with a full bar (scaled
# by each song's own bar length via --pad-bars, not a fixed beat count) of
# real, untransformed context on each side of the 1-bar core window instead
# of just 1 beat -- gives the model roughly the same neighborhood it would
# see if chunk-bars were 3 instead of 1, but still only the center bar's
# content is pooled/pushed through the contrastive loss.

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/40songs_1bar_v10_pad1bar
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/40songs_1bar_v10_pad1bar \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.0 \
    --pad-bars 1.0
