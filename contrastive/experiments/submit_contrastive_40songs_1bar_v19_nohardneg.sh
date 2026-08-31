#!/bin/bash
#SBATCH --job-name=cl_40songs_1bar_v19_nohardneg
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A100:1
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_40songs_1bar_v19_nohardneg_%j.log
#
# v19_nohardneg: identical to v19 (dpitch-fixed backbone, bb=0.3, head,
# attention pooling, same 7-transform exclusion list -- di_pa/ci_pa/fr_seq/
# fr_single/rt_ra/pr/ci, 14 transforms used) EXCEPT --hard-negatives is
# dropped entirely (plain shuffled in-batch negatives).
#
# Fills a real gap in the paper's ablation tables: the existing hard-negative
# on/off pair (v21/v21_nohardneg) uses the 11-transform set, while the
# existing pooling on/off pair (v17/v19) uses the 14-transform set, so
# neither pairwise comparison shares a transform count with the other and
# they can't be read side by side. This run holds the transform set fixed at
# v19's 14 so the pooling table (Mean/Attention) and the negative-sampling
# table (On/Off) can both anchor on the same transform count.

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/40songs_1bar_v19_nohardneg
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/40songs_1bar_v19_nohardneg \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.3 \
    --exclude-transforms di_pa ci_pa fr_seq fr_single rt_ra pr ci \
    --pool attention
