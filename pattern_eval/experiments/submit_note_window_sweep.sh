#!/bin/bash
#SBATCH --job-name=note_win
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#SBATCH --output=/scratch/jhenson3/analysis_out/pattern_recognition/slurm_note_win_%j.log
# NOTE: --output must point at a directory that ALREADY exists.
#
# Note-count window sweep: 4 / 5 / 6 notes, plus 1bar as the reference point.
#   encodings : per_window | whole_piece   (padded dropped -- it was within
#               0.008 of both in the previous sweep, so it adds nothing)
#   formats   : per_window only            (merging is a dead end at sensible
#               window sizes: 0.338 -> 0.245 -> 0.178 at 1bar)
#   ckpts     : pretrain | v19
#
# Reports Est-F / Occ-F / 3L-F for every configuration. Occ-F is the metric to
# read -- Est-F is beaten by a trivial baseline on 26/26 pieces and 3L-F
# inherits that weakness.
#
# Context: window size is the dominant lever found so far -- 1-beat gives
# Occ-F 0.118 with 18/26 pieces at exactly zero, while 1-bar and 5-note give
# ~0.34 with only 2/26 zero. This sweep looks for the peak of that curve.

set -euo pipefail

WORKDIR=/home/jhenson3/transformations/pitch_transformations
OUT=/scratch/jhenson3/analysis_out/pattern_recognition/note_window_sweep
mkdir -p "$OUT"

module load gcc
source ~/RAModel/.venv/bin/activate

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

export ENC_WINDOWS="4note,5note,6note,1bar"
export ENC_ENCODINGS="per_window,whole_piece"
export ENC_FORMATS="per_window"

cd "$OUT"
python "$WORKDIR/encoding_context_compare.py" 2>&1 | grep -v "mxl timing"

echo
echo "ALL DONE -- results in $OUT"
