#!/bin/bash
#SBATCH --job-name=cl_40songs_1bar_v11_hardneg
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_40songs_1bar_v11_hardneg_%j.log
#
# v11 trial (3/3): offline stat-based hard negatives. Same as v11_newtf
# (randomized sp_pt/pa_tt + same-song negative masking) plus
# --hard-negatives: each training batch groups windows that are nearest
# neighbors in note-stat space (n_notes / pitch_mean / note_density /
# dur_mean -- the surface stats the correlation analysis found the
# embeddings lean on), preferring different-song neighbors. In-batch
# negatives therefore LOOK alike on surface stats but differ musically,
# forcing the model to separate them on something other than those stats.

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/40songs_1bar_v11_hardneg
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/40songs_1bar_v11_hardneg \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.0 \
    --hard-negatives
