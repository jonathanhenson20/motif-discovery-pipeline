#!/bin/bash
#SBATCH --job-name=diag_wide
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=4:00:00
#SBATCH --output=/scratch/jhenson3/analysis_out/pattern_recognition/slurm_diag_wide_%j.log
# NOTE: --output must point at a directory that ALREADY exists.
#
# STAGE A, wider grid. The first sweep's best config sat on the grid BOUNDARY
# (v19, pctl90 = lowest tested, min3 = shortest tested, Occ 0.263), which
# usually means the peak was never reached. This extends downward in both
# parameters to find out whether diagonal extraction is genuinely beaten by
# fixed windows or merely mis-tuned.
#
#   first sweep : pctl 90,93,95,97  x  min_len 3,4,5,7  -> best Occ 0.263
#   this sweep  : pctl 78,82,86,90  x  min_len 2,3,4    -> is there a peak below 90?
#
# Baseline to beat: 5-note fixed windows, Est 0.776 / Occ 0.344 / 3L 0.354,
# 24/26 pieces non-zero.
#
# Watch the pats/piece column: the first sweep already generated ~60 patterns
# per piece at pctl90, and looser thresholds will generate more. If Occ-F rises
# only while pattern count explodes, that is over-generation buying recall at
# the cost of precision, not a real improvement -- 3L-F is the check on that.

set -euo pipefail

WORKDIR=/home/jhenson3/transformations/pitch_transformations
OUT=/scratch/jhenson3/analysis_out/pattern_recognition/diagonal_extract_wide
mkdir -p "$OUT"

module load gcc
source ~/RAModel/.venv/bin/activate

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

export DIAG_PCTLS="78,82,86,90"
export DIAG_MIN_LENS="2,3,4"
export DIAG_SMOOTH=3
export DIAG_GAP=1

cd "$OUT"
python "$WORKDIR/diagonal_extract.py" 2>&1 | grep -v "mxl timing"

echo
echo "ALL DONE -- results in $OUT"
