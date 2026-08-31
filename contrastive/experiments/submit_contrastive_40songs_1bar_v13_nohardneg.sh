#!/bin/bash
#SBATCH --job-name=cl_40songs_1bar_v13_nohardneg
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_40songs_1bar_v13_nohardneg_%j.log
#
# Companion to submit_contrastive_40songs_1bar_v13.sh: identical recipe with
# ONLY --hard-negatives removed, isolating hard-negative batch mining as the
# single variable under test (same pattern as the earlier v12 nohardneg
# ablation). Same-song exclusion is unconditional in module.py's
# _exclude_mask/_same_song_mask regardless of this flag, so "negatives are
# different songs only, same-piece masked out" holds either way -- this only
# changes whether in-batch negatives are stat-clustered (hard-negative) or
# plain random.
#
# Motivation: the v12-vs-pretrained_dpitch cos-summary comparison showed r/pr
# (retrograde family) regressed under fine-tuning despite being ungated,
# always-eligible transforms. Leading hypothesis: HardNegativeBatchSampler's
# stat vector (n_notes/pitch_mean/note_density/dur_mean -- confirmed to have
# zero shape/contour terms) can't distinguish a window from its own
# retrograde, since reversing note order leaves all four of those stats
# unchanged -- so retrograde positives are exactly the case most likely to
# get diluted by same-stat negatives during hard-negative batching. This run
# tests that directly by removing the mechanism.
#
# Run this alongside (not instead of) submit_contrastive_40songs_1bar_v13.sh
# so results are directly comparable and effects (register jitter vs hard-
# negative removal) can be attributed separately.

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/40songs_1bar_v13_nohardneg
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/40songs_1bar_v13_nohardneg \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.3 \
    --no-proj-head \
    --register-jitter-semitones 4
