#!/bin/bash
#SBATCH --job-name=cl_v9_ph512
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_40songs_1bar_dpitch_v9_projhidden512_%j.log
#
# v9 + proj-hidden=512 (larger projection head): identical to v9 (frozen
# backbone, backbone-lr-scale=0.0) except proj-hidden. Mirrors v6's
# proj-hidden=512 variant of v5, but on top of the frozen-backbone setting
# instead -- v6/v7 never tested proj-hidden size in combination with a
# frozen backbone.

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/40songs_1bar_dpitch_v9_projhidden512
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/40songs_1bar_dpitch_v9_projhidden512 \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.0 \
    --proj-hidden 512
