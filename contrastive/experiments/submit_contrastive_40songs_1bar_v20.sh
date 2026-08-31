#!/bin/bash
#SBATCH --job-name=cl_40songs_1bar_v20
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_40songs_1bar_v20_%j.log
#
# v20: identical to v19 (dpitch-fixed backbone, bb=0.3, head, hard-negatives,
# attention pooling) EXCEPT two more transforms are excluded from the
# training positives: fr_trunc_head, fr_trunc_tail, and pa_ra_an.
# (pr -- pitch-only retrograde -- was already excluded in v19 and stays
# excluded here; bare pa, Pitch Alteration, stays IN the training set,
# unchanged from v19.)
#
# Motivation: fr_trunc_head/fr_trunc_tail were the only two fragmentation
# variants v19 actually trained on -- dropping them means this run has NO
# fragmentation-family transform in its positives at all (fr_seq/fr_single
# were already excluded in v19). pa_ra_an (combined pitch-alteration +
# rhythm-alteration) is dropped too, so no transform in the training set
# carries a pitch-alteration component except bare pa itself -- cleaner
# signal for reading pa's own before/after numbers next time.
#
# Everything else (13 -> 10 remaining transforms) is unchanged from v19:
# rt_aug, rt_dim, ra, ra_an, ra_off, sp_pt, r, pa, pa_tt, di

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/40songs_1bar_v20
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/40songs_1bar_v20 \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.3 \
    --hard-negatives \
    --exclude-transforms di_pa ci_pa fr_seq fr_single rt_ra pr ci fr_trunc_head fr_trunc_tail pa_ra_an \
    --pool attention
