#!/bin/bash
#SBATCH --job-name=cl_40songs_1bar_v16
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_40songs_1bar_v16_%j.log
#
# v16: identical to v15 (backbone-lr-scale 0.3, like v8, + head + hard-
# negatives -- see submit_contrastive_40songs_1bar_v15.sh) EXCEPT 7 of the 19 named
# transforms are removed from the random draw entirely: di_pa, ci_pa,
# fr_seq, fr_single, rt_ra, pr, ci. Question being tested: are these 7
# actually contributing useful invariance, or just adding noise to the
# positive-pair signal -- 12 remain (rt_aug, rt_dim, ra, ra_an, ra_off,
# sp_pt, r, pa, pa_tt, di, pa_ra_an, fr_trunc_head, fr_trunc_tail).
# New --exclude-transforms flag added to train_contrastive.py for this --
# mutates dataset.TRANSFORMS/TRANSFORM_NAMES at the module level before
# dataset construction, so both dataset classes' _random_transform calls see
# the reduced set automatically.

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/40songs_1bar_v16
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/40songs_1bar_v16 \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.3 \
    --hard-negatives \
    --exclude-transforms di_pa ci_pa fr_seq fr_single rt_ra pr ci
