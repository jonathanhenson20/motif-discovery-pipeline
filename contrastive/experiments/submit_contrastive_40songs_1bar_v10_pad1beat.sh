#!/bin/bash
#SBATCH --job-name=cl_40songs_1bar_v10_pad1beat
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_40songs_1bar_v10_pad1beat_%j.log
#
# v10 padding trial (1/3): identical to v9 (frozen backbone, 40 songs/dataset,
# 1-bar core windows, 25 epochs) except each window's graph also includes 1
# beat of real, untransformed context on each side -- mirrors urpattern_eval's
# get_embeddings_padded_context trick on the training side. Only the core bar
# gets the positive's pitch/rhythm transform; padding notes are pooled out of
# the graph-level embedding via core_mask (see dataset.py / module.py). This
# is the smallest-context of the 3 padding trials (v10_pad1bar, v10_padwhole
# are the other two) -- compare val/loss and downstream Gap/ARI against v9 to
# see whether ANY padded context helps a 1-bar window at all.

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/40songs_1bar_v10_pad1beat
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/40songs_1bar_v10_pad1beat \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.0 \
    --pad-beats 1.0
