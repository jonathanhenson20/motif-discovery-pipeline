#!/bin/bash
#SBATCH --job-name=cl_wp_wholepc
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_wp_wholepiece_%j.log
#
# 2026-11-03, mentor direction: bake whole-piece context INTO training
# (not just swap it in at eval time, which measurably HURT on BPS -- Occ-F
# 0.300->0.265 on tismir, 0.301->0.249 on v28; most likely a train/eval
# context-size mismatch, since those checkpoints were trained on small
# isolated windows). weighted_padcrop's exact recipe otherwise (same
# note-count windows, frequency-weighted draw, attention pooling, hard
# negatives, backbone-lr-scale) -- only --note-pad-fraction 0.5 --note-pad-
# mode transform_crop is swapped for --pad-whole-piece --note-pad-mode real
# (+ --max-windows-per-song, new), so this is a direct, single-variable
# comparison against the established best checkpoint.
#
# standard partition, NOT gpu -- the bottleneck here is CPU-side graph
# construction (confirmed via direct timing, not GPU-eligible model compute:
# the backbone is a ~700K-param GNN), and this cluster's gpu partition only
# grants 4 CPUs vs standard's 16 -- 4x less DataLoader parallelism for
# exactly the thing that's slow, so standard should be faster here despite
# no GPU.
#
# IMPORTANT caveats, confirmed via smoke_test_pad_whole_piece.py under real
# time pressure before committing this job (do not change
# PAD_WHOLE_PIECE_MAX_EACH_SIDE in dataset.py without re-running that check):
#   - A literal "every note in the song" pad is O(song length) PER WINDOW
#     (O(song length^2) per song) and timed out building windows for just 9
#     songs -- real training songs run 500-8282 notes (cmad averages 3525,
#     max 8282 -- far denser than anything else in the pool). dataset.py's
#     PAD_WHOLE_PIECE_MAX_EACH_SIDE bounds each side instead -- NOT literally
#     "whole piece" for most songs, a validated-safe large-context
#     compromise instead.
#   - Performance does NOT scale smoothly with that cap either, and is
#     DENSITY-dependent, not just note-count-dependent: on pop909, cap=50
#     built graphs in <15ms but cap=100 (~2x the nodes) took ~3.8 SECONDS/
#     window; on cmad (denser, more simultaneous voices), even cap=50 timed
#     out, while cap=30 was fast (<10ms). This is a real cliff in
#     pattern_to_data/build_candidates's edge-building, not root-caused
#     further under time pressure (would need profiling build_candidates
#     itself). PAD_WHOLE_PIECE_MAX_EACH_SIDE=30 is validated fast on
#     bachchorales/pop909/cmad -- the shortest, longest, and densest of the
#     9 training datasets -- but the other 6 were NOT individually timed.
#   - --max-windows-per-song 40 (new) caps how many windows any one song
#     contributes (random subsample, not just the first K) -- without it, a
#     cmad-scale song could still contribute hundreds of windows even with
#     each one individually fast, inflating total epoch time and risk
#     exposure for free. Matches --max-songs-per-dataset's existing "40"
#     convention. --batch-size 64 (half of weighted_padcrop's 128) is kept
#     as an extra safety margin given the 6 untested datasets.
#
# Self-chains BPS + 26-piece eval (both per_window AND whole_piece encoding,
# discovery + retrieval, shared + isolated) via a plain `sbatch` call at the
# very end -- only runs if training exits 0 (set -e), no --dependency/job-ID
# juggling needed since this script IS the one SLURM is already tracking.

set -euo pipefail
module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16

OUT=~/contrastive/runs/40songs_weighted_padcrop_wholepiece
mkdir -p "$OUT"

python ~/contrastive/train_contrastive.py \
    --out-dir "$OUT" \
    --epochs 25 --batch-size 64 --num-workers 4 --max-songs-per-dataset 40 \
    --backbone-lr-scale 0.3 --hard-negatives --pool attention \
    --window-unit notes --n-notes-weighted \
    --pad-whole-piece --note-pad-mode real --max-windows-per-song 40 \
    --save-every-n-epochs 5

echo "training done -- submitting eval"
sbatch /home/jhenson3/contrastive/submit_eval_weighted_padcrop_wholepiece.sh
