#!/bin/bash
#SBATCH --job-name=cl_40songs_1bar_v22
#SBATCH --partition=gpu
#SBATCH --account=nsfmlw2026
#SBATCH --gres=gpu:A100:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_40songs_1bar_v22_%j.log
#
# v22: same recipe as v21_nohardneg (the better of the two hard-negative
# ablations -- see submit_contrastive_40songs_1bar_v21_nohardneg.sh; dropping
# hard-negatives entirely recovered more of the pa/retrograde regression than
# v21's narrower --hard-neg-drop-pitch-mean did), EXCEPT bare `pa` is
# excluded and `pa_chromatic` is trained instead.
#
# Motivation: `pa` (Pitch Alteration) is still the single worst-regressing
# transform even in v21_nohardneg (centered cos 0.889 pretrain -> 0.784
# v21_nohardneg -- better than v19/v20/v21 but still net BELOW doing
# nothing). One remaining difference between training and eval for `pa`:
# both pass the real key signature through when available (same dispatch
# code, _random_transform in dataset.py vs. analyze_transforms.py), so for
# keyed songs they already match -- but `pa`'s own p_diatonic=0.7 default
# means most alterations land on a nearby IN-SCALE pitch rather than a pure
# chromatic one, and that diatonic-bias behavior is itself untested as a
# cause (as opposed to just the training/eval key_sig mismatch, which is
# real but minor and limited to keyless-song windows). `pa_chromatic`
# (added to dataset.py/analyze_transforms.py this session) forces
# key_signature=None unconditionally, so every alteration is pure chromatic,
# identically on both sides, with zero ambiguity -- isolates whether the
# diatonic-bias branch itself is the problem.
#
# 10 remaining transforms (same count as v21_nohardneg, pa swapped for
# pa_chromatic): rt_aug, rt_dim, ra, ra_an, ra_off, sp_pt, r, pa_chromatic,
# pa_tt, di

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/40songs_1bar_v22
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/40songs_1bar_v22 \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.3 \
    --exclude-transforms di_pa ci_pa fr_seq fr_single rt_ra pr ci fr_trunc_head fr_trunc_tail pa_ra_an pa \
    --pool attention
