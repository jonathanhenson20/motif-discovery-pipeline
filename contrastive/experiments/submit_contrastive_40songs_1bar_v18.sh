#!/bin/bash
#SBATCH --job-name=cl_40songs_1bar_v18
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_40songs_1bar_v18_%j.log
#
# v18: what v15's OWN COMMENT actually argued for (bb=0.3, head, hard-
# negatives, ALL 19 transforms -- no --exclude-transforms) -- the histogram-
# sweep reasoning v15's script wrote down but its real --backbone-lr-scale
# flag (0.0) didn't follow. See v17's header for the full v15/v16
# comment-vs-flag mismatch and the new dpitch-fixed backbone this uses.
#
# v17 and v18 differ ONLY in --exclude-transforms (v17: 12 transforms,
# v18: all 19) -- everything else identical, so comparing them isolates
# whether the 7 excluded transforms (di_pa, ci_pa, fr_seq, fr_single,
# rt_ra, pr, ci) help or hurt on the new backbone.

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/40songs_1bar_v18
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/40songs_1bar_v18 \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.3 \
    --hard-negatives
