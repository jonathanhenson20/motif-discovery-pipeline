#!/bin/bash
#SBATCH --job-name=stageb_eval
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=5:00:00
#SBATCH --output=/scratch/jhenson3/analysis_out/pattern_recognition/slurm_stageb_eval_%j.log
# NOTE: --output must point at a directory that ALREADY exists.
#
# THE STAGE B VERDICT: tismir (no CL) vs v24 (window CL, control) vs v25
# (window CL + note-correspondence loss), on both discovery methods.
#
# Predictions, made before running:
#   * 5-note windows: v25 ~ v24 (pooling can wash out note-level structure);
#     both probably ~tismir, since CL has never helped window clustering.
#   * DIAGONAL TRACING: v25 > v24 if Stage B works -- sharpening the note x note
#     similarity diagonals is literally what the note loss optimises, and this
#     is the one eval where fine-tuning has ever helped (old v19 0.263 vs old
#     pretrain 0.212).
#
# Context: v25's window-level val loss (0.725) is worse than v24's (0.555), so
# the objectives partly compete at weight 1.0 -- if v25 wins at diagonal tracing
# while losing a little at window clustering, that's the expected trade, not a
# contradiction.

set -euo pipefail

WORKDIR=/home/jhenson3/transformations/pitch_transformations
OUT=/scratch/jhenson3/analysis_out/pattern_recognition/stageb_eval
mkdir -p "$OUT"

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

cd "$OUT"

echo "############ (1) 5-NOTE WINDOWS: tismir vs v24 vs v25 ############"
ENC_CKPTS="tismir,v24,v25" ENC_WINDOWS="5note" ENC_ENCODINGS="per_window" \
ENC_FORMATS="per_window" ENC_VOICES="concatenated" \
python "$WORKDIR/encoding_context_compare.py" 2>&1 | grep -v "mxl timing"

echo
echo "############ (2) DIAGONAL TRACING: tismir vs v24 vs v25 ############"
DIAG_CKPTS="tismir,v24,v25" DIAG_PCTLS="90,93,95" DIAG_MIN_LENS="3,4,5" \
python "$WORKDIR/diagonal_extract.py" 2>&1 | grep -v "mxl timing"

echo
echo "############ (3) REPORT-STYLE 26-AVG (ARI/F1/Gap + Est/Occ/3L) ############"
WL_OUT_DIR="$OUT/window_level" WL_WINDOWS="5note,1beat" \
python "$WORKDIR/window_level_26avg.py" 2>&1 | grep -v "mxl timing"

echo
echo "ALL DONE -- results in $OUT"
