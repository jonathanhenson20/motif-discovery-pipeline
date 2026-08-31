#!/bin/bash
#SBATCH --job-name=cl_40songs_1bar_dpitch_v9
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_40songs_1bar_dpitch_v9_%j.log
#
# v9: identical to v5 except backbone-lr-scale=0.0 -- completely frozen
# backbone (only the projection head trains). Extends the v5(0.1)/v8(0.3)/
# v4(1.0) sweep down to the other end: does ANY backbone movement help over
# a fully frozen one, or does the projection head alone already capture most
# of the pattern-recognition signal? If v9 does reasonably well on ARI/Gap
# despite zero backbone adaptation, that's evidence the pretrained backbone's
# representation was already good and contrastive fine-tuning's main value is
# just the projection head. If v9 is clearly worse than v5, that confirms
# some backbone movement is necessary, not just projection-head training.

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/40songs_1bar_dpitch_v9
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/40songs_1bar_dpitch_v9 \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.0
