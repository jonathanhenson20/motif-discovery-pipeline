#!/bin/bash
#SBATCH --job-name=cl_40songs_1bar_v10_padwhole
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=8:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_40songs_1bar_v10_padwhole_%j.log
#
# v10 padding trial (3/3): whole-piece context. Unlike v10_pad1beat/pad1bar
# (one small padded graph per window), this uses WholePieceContrastiveDataset
# -- one item per SONG, not per window. The backbone encodes the whole real
# piece once (anchor) and one piece where every 1-bar window's core notes are
# independently transformed (positive), then each window's embedding is
# sliced out of those two encodings and pooled. Encoding once per song
# instead of once per window avoids re-encoding heavily overlapping context
# over and over (would be quadratic in window count if done the padded-graph
# way here, since every window's "padding" is the entire rest of the song).
#
# --batch-size is in SONGS here, not windows (unlike the other two trials) --
# a song's whole-piece graph is much bigger than a single window's, so a much
# smaller batch size is used to keep memory comparable.

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/40songs_1bar_v10_padwhole
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/40songs_1bar_v10_padwhole \
    --epochs 25 \
    --batch-size 8 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.0 \
    --whole-piece
