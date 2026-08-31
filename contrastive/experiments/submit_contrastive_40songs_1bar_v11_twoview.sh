#!/bin/bash
#SBATCH --job-name=cl_40songs_1bar_v11_twoview
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_40songs_1bar_v11_twoview_%j.log
#
# v11 trial (2/3): classic-SimCLR two-view positives. Same as v11_newtf
# (randomized sp_pt/pa_tt + same-song negative masking) plus --two-view:
# BOTH members of each positive pair are independent random transforms of
# the window, instead of pairing the raw original with one transform --
# the model must match e.g. a transposed view against a retrograded view,
# never getting the untransformed ground truth as an anchor.

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/40songs_1bar_v11_twoview
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/40songs_1bar_v11_twoview \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.0 \
    --two-view
