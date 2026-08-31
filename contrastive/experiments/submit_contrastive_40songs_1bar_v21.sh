#!/bin/bash
#SBATCH --job-name=cl_40songs_1bar_v21
#SBATCH --partition=gpu
#SBATCH --account=nsfmlw2026
#SBATCH --gres=gpu:A100:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_40songs_1bar_v21_%j.log
#
# v21: identical to v20 (dpitch-fixed backbone, bb=0.3, head, hard-negatives,
# attention pooling, same --exclude-transforms list) EXCEPT one change:
# --hard-neg-drop-pitch-mean, so HardNegativeBatchSampler groups batches on
# n_notes/note_density/dur_mean only, no longer pitch_mean.
#
# Motivation: the v19/v20 cos-summary comparison showed every PITCH-only
# transform regressed after fine-tuning vs. the pretrain_dpitch baseline --
# including ones explicitly trained as positives (di, pa_tt, sp_pt, pa), not
# just the excluded ones (ci, pr). pa_tt (pure transposition) is the clean
# tell: the backbone's dpitch/interval edge features make it invariant to
# transposition BY CONSTRUCTION, so pretrain already scored it near-free at
# 0.94 centered cosine sim with zero training -- yet v19/v20 fine-tuning
# still dragged it down to 0.76/0.82. That means fine-tuning is actively
# eroding a pre-existing invariance, not just failing to learn a hard one.
# _window_stat_vector's docstring: pitch_mean is one of the 4 stats used to
# pick hard negatives, and pitch_mean is exactly the axis transposition/
# inversion/pitch-alteration move a window along -- so the hard-negative
# term was pushing the anchor away from other windows sharing its pitch
# register at the same time the positive term pulled a pitch-transformed
# version of that anchor toward it. This run removes that one axis to see
# if it's the dominant cause, holding everything else (transform set, tau,
# backbone-lr-scale, batch size) fixed vs. v20 for a clean single-variable
# ablation.
#
# GPU this time (v17-v20 all ran --partition=standard/CPU) -- train_contrastive.py
# already auto-selects accelerator="gpu" if torch.cuda.is_available(), the
# CPU runs just never had a GPU to find.

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/40songs_1bar_v21
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/40songs_1bar_v21 \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.3 \
    --hard-negatives \
    --hard-neg-drop-pitch-mean \
    --exclude-transforms di_pa ci_pa fr_seq fr_single rt_ra pr ci fr_trunc_head fr_trunc_tail pa_ra_an \
    --pool attention
