#!/bin/bash
#SBATCH --job-name=cl_20songs_1bar_dpitch_v3
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_20songs_1bar_dpitch_v3_%j.log
#
# Same as v2 (fixed transform set, includes pa_tt/di) but 25 epochs instead of
# 10 -- v2 showed rhythm gains shrank vs v1 since the same training budget now
# spreads across 8 transforms instead of 6, so more epochs should let every
# transform (pitch AND rhythm) get closer to its v1-level exposure instead of
# trading one off against the other. Also matches the earlier 18-combo sweep
# finding (on the old backbone) that 25 epochs consistently beat 10.

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/20songs_1bar_dpitch_v3
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/20songs_1bar_dpitch_v3 \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 20 \
    --chunk-bars 1
