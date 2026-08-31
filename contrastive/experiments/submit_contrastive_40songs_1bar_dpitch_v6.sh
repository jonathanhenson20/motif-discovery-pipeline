#!/bin/bash
#SBATCH --job-name=cl_40songs_1bar_dpitch_v6
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_40songs_1bar_dpitch_v6_%j.log
#
# v6: identical to v5 except proj-hidden=512 instead of the default 256.
# Note: proj-hidden only affects the discarded projection head used to compute
# the contrastive loss during training -- it's never part of the saved
# backbone_finetuned.ckpt, so this tests whether a wider/narrower projection
# head changes what the BACKBONE learns as a side effect of training dynamics,
# not a direct architecture change to the eval checkpoint.

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/40songs_1bar_dpitch_v6
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/40songs_1bar_dpitch_v6 \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.1 \
    --proj-hidden 512
