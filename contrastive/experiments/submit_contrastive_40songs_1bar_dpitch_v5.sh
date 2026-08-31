#!/bin/bash
#SBATCH --job-name=cl_40songs_1bar_dpitch_v5
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_40songs_1bar_dpitch_v5_%j.log
#
# v5: identical to v4 (40 songs/dataset, 25 epochs, fixed transform set incl.
# pa_tt/di) except backbone-lr-scale=0.1 instead of 1.0 -- isolates whether the
# extra data alone (vs v3's 20 songs) gives similar gains WITHOUT the fully-
# unfrozen backbone that caused v4's Debussy discriminability regression
# (embedding-space compression from an unconstrained encoder run past the
# point where real invariance gains plateaued). If v5 looks like v3-but-bigger
# with no Debussy cost, that confirms the backbone-lr-scale is what's actually
# risky, not the extra data.

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/40songs_1bar_dpitch_v5
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/40songs_1bar_dpitch_v5 \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.1
