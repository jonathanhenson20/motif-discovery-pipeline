#!/bin/bash
#SBATCH --job-name=cl_40songs_1bar_dpitch_v7
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_40songs_1bar_dpitch_v7_%j.log
#
# v7: identical to v5 except proj-hidden=64 instead of the default 256.
# Same caveat as v6: proj-hidden is discarded before saving the backbone, so
# this tests an indirect training-dynamics effect, not a checkpoint
# architecture change.

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/40songs_1bar_dpitch_v7
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/40songs_1bar_dpitch_v7 \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.1 \
    --proj-hidden 64
