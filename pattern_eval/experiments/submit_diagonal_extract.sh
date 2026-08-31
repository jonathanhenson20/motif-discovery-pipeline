#!/bin/bash
#SBATCH --job-name=diag_ext
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=4:00:00
#SBATCH --output=/scratch/jhenson3/analysis_out/pattern_recognition/slurm_diag_ext_%j.log
# NOTE: --output must point at a directory that ALREADY exists.
#
# STAGE A: variable-extent motif discovery by tracing diagonals in the
# whole-piece note x note similarity matrix, using the EXISTING pretrained
# encoder -- no training, no new model. Tests whether current embeddings
# already support alignment-based extraction before investing in the
# note-level training objective (Stage B).
#
# Baseline to beat: fixed 5-note / 1-bar windows, Est 0.776 / Occ 0.344,
# 24/26 pieces non-zero.
#
# Grid calibrated on Bach-Invention1, whose true occurrences are mostly 7
# notes: pctl99/min5 produced median span 10 (best possible cardinality
# 7/10 = 0.70, under the 0.75 gate -> Occ-F exactly 0), while pctl95/min5
# produced median span 8. So the useful range is LOOSER thresholds, not
# tighter -- hence 90-97 rather than 97-99.5.

set -euo pipefail

WORKDIR=/home/jhenson3/transformations/pitch_transformations
OUT=/scratch/jhenson3/analysis_out/pattern_recognition/diagonal_extract
mkdir -p "$OUT"

module load gcc
source ~/RAModel/.venv/bin/activate

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

export DIAG_PCTLS="90,93,95,97"
export DIAG_MIN_LENS="3,4,5,7"
export DIAG_SMOOTH=3
export DIAG_GAP=1

cd "$OUT"
python "$WORKDIR/diagonal_extract.py" 2>&1 | grep -v "mxl timing"

echo
echo "ALL DONE -- results in $OUT"
