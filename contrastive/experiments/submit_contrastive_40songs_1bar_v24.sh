#!/bin/bash
#SBATCH --job-name=cl_40songs_1bar_v24
#SBATCH --partition=gpu
#SBATCH --account=nsfmlw2026
#SBATCH --gres=gpu:A100:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_40songs_1bar_v24_%j.log
#
# v24: v19's EXACT recipe (hard-negatives kept, --pool attention, same
# epochs/batch-size/backbone-lr-scale, same base exclude list: di_pa ci_pa
# fr_seq fr_single rt_ra pr ci), with pa AND r (retrograde) ALSO excluded
# from training entirely.
#
# Motivation: pa and r are the two transforms whose centered-cosine
# invariance regressed below the untrained pretrain baseline in v19, despite
# both being directly in the training objective. Removing hard-negatives
# (v21_nohardneg) only partially closed the gap for both, so hard-negative
# mining alone doesn't fully explain it. This tests a different question:
# does excluding pa/r from training entirely leave their invariance back at
# the untrained baseline, or does training on the OTHER 8 transforms (same
# shared embedding space, same backbone) still drag pa/r down indirectly
# even with zero direct training pressure on them? Either answer is
# informative -- if invariance recovers to ~pretrain levels, that argues for
# dropping pa/r from the final training recipe; if it doesn't, that argues
# the regression isn't really about pa/r specifically being trained on at
# all, but something structural about the shared embedding space.
#
# 11 remaining transforms (v19's 13, minus pa and r): rt_aug, rt_dim, ra,
# ra_an, ra_off, sp_pt, pa_tt, di, pa_ra_an, fr_trunc_head, fr_trunc_tail.
# Note: pa_ra_an (combined pitch-alteration + rhythm-alteration) still
# carries a pitch-alteration component even with bare pa excluded -- left in
# since only pa/r specifically were named, but flag if this run's pa number
# still looks off, since that's the same caveat v20's original exclude-list
# change raised.

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/40songs_1bar_v24
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/40songs_1bar_v24 \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.3 \
    --hard-negatives \
    --exclude-transforms di_pa ci_pa fr_seq fr_single rt_ra pr ci pa r \
    --pool attention
