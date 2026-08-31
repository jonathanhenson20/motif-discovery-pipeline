#!/bin/bash
#SBATCH --job-name=cl_40songs_1bar_v11_newtf
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_40songs_1bar_v11_newtf_%j.log
#
# v11 trial (1/3): transform-fix baseline. Identical training setup to v9
# (frozen backbone, projection head only, 1-bar windows, 40 songs/dataset)
# but with the two code fixes now in dataset.py:
#   - sp_pt randomizes k over +-12 semitones per window (was hardcoded k=5)
#   - pa_tt randomizes n over +-4 diatonic steps (was hardcoded n=1)
#   - same-song windows are excluded from the InfoNCE negative set
#     (info_nce_masked + per-batch song_id mask)
# Isolates "did fixing the transforms + negative masking alone help" before
# the two-view / hard-negative variants change anything else.

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/40songs_1bar_v11_newtf
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/40songs_1bar_v11_newtf \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.0
