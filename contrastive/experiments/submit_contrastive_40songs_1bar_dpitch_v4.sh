#!/bin/bash
#SBATCH --job-name=cl_40songs_1bar_dpitch_v4
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_40songs_1bar_dpitch_v4_%j.log
#
# v4: same fixed transform set as v2/v3 (includes pa_tt/di), 25 epochs (same as
# v3, which cleanly beat v1's rhythm gains AND v2's pitch gains), 40 songs/
# dataset instead of 20 (cmad tops out at 22 songs and bachchorales/barbershop/
# urmp at 44-53, so this roughly doubles usable data for those four and gives
# real headroom to cocopops/pop909cl/nottingham/bimmuda; melodyhub/essen are
# effectively uncapped at any reasonable number so this doesn't change their
# contribution's balance vs the other 8 datasets), PLUS backbone-lr-scale=1.0
# (fully unfrozen backbone) -- the single strongest lever from the earlier
# 18-combo sweep on the old backbone, not yet tested with the fixed transform
# set. ~2x the windows/epoch of v3, so expect roughly 2x wall-clock (~60-70min)
# -- time bumped to 6h accordingly.

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/40songs_1bar_dpitch_v4
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/40songs_1bar_dpitch_v4 \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 1.0
