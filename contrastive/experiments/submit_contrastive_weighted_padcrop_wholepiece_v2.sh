#!/bin/bash
#SBATCH --job-name=cl_wp_wp_v2
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_wp_wholepiece_v2_%j.log
#
# 2026-11-03: better-balanced replacement for both the original full-scope
# attempt (killed -- ~21h projected, 40 songs/dataset x 25 epochs x no
# windows-per-song cap, since that job predated --max-windows-per-song
# being added to the script) and the "_fast" stopgap (10 songs/dataset --
# full song diversity cut, risking an undertrained/unrepresentative
# checkpoint). This keeps --max-songs-per-dataset 40 (full song diversity,
# every song in the pool represented) and instead caps --max-windows-per-
# song 10 (measured: 3420 total windows across all 9 datasets, 23% of the
# uncapped 14918 -- estimated ~4.8h for the full 25 epochs, vs ~21h
# uncapped). Random subsample per song (not first-K), so coverage isn't
# biased toward any song's opening.
#
# Confirmed via direct, repeated timing (dataset.py's extract_note_windows,
# not the training job itself) that plain window EXTRACTION is fast (<1s
# for all 9 datasets at 40 songs/dataset, 14918 windows total) -- the
# dominant cost is per-window GRAPH CONSTRUCTION under --pad-whole-piece
# (pattern_to_data/build_candidates), which --max-windows-per-song directly
# reduces by cutting total window count, independent of song count.

set -euo pipefail
module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16

OUT=~/contrastive/runs/40songs_weighted_padcrop_wholepiece_v2
mkdir -p "$OUT"

python ~/contrastive/train_contrastive.py \
    --out-dir "$OUT" \
    --epochs 25 --batch-size 64 --num-workers 4 --max-songs-per-dataset 40 \
    --backbone-lr-scale 0.3 --hard-negatives --pool attention \
    --window-unit notes --n-notes-weighted \
    --pad-whole-piece --note-pad-mode real --max-windows-per-song 10 \
    --save-every-n-epochs 5

echo "training done -- submitting eval"
sbatch /home/jhenson3/contrastive/submit_eval_weighted_padcrop_wholepiece_v2.sh
