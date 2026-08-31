#!/bin/bash
#SBATCH --job-name=cl_40songs_1bar_v12
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_40songs_1bar_v12_%j.log
#
# v12: v8-based (backbone-lr-scale 0.3 -- the partially-unfrozen setting that
# beat v9/pretrain on most Bach configs) + NO projection head (InfoNCE runs
# directly on the pooled backbone embedding, so ALL learning lands in the
# backbone that downstream evals actually load -- fixes the frozen-backbone
# blind spot that made v9/v11 backbone evals measure pretrain+noise) +
# offline stat-based hard negatives. Positives stay original + one transform
# (NOT two-view). Inherits the v11 fixes baked into dataset.py: randomized
# sp_pt (+-12 semitones), randomized pa_tt (+-4 diatonic steps), same-song
# windows excluded from the InfoNCE negative set.
#
# Rerun (this is the 3rd pass) after two more fixes:
#   - POP909 key signature: MIDI-meta-first / pop909_data.json-phrase-fallback
#     priority chain, replacing the unreliable key_audio.txt audio-chroma
#     source (confirmed to confuse relative major/minor keys, which wrecked
#     di/pa_tt's tonic-anchored math specifically). POP909's stale "1/4"
#     time-signature tag is now also treated as 4/4 when building measure
#     bins, so "1 bar" is an actual bar instead of 1 beat.
#   - _random_transform (dataset.py) now uses a running-deficit priority
#     instead of a flat shuffle, so the fragmentation family (fr_seq/
#     fr_single/fr_truncate), which fails its note floor far more often than
#     the other 16 transforms, actually gets a fair ~1/19 share of training
#     exposure instead of losing the "first success wins" race almost every
#     time.

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/40songs_1bar_v12
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/40songs_1bar_v12 \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.3 \
    --no-proj-head \
    --hard-negatives
