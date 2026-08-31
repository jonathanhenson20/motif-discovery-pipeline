#!/bin/bash
#SBATCH --job-name=bl_siatec
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=6:00:00
#SBATCH --output=/scratch/jhenson3/analysis_out/pattern_recognition/slurm_bl_siatec_%j.log
# NOTE: --output must point at a directory that ALREADY exists.
#
# BASELINE 2 of 3: SIATECCompress + Segment/BB (Meredith, MIREX 2013),
# reimplemented from the paper's pseudocode -- OMNISIA ships as an Eclipse
# project and the cluster has only java/25, so building it was the riskier path
# than implementing Figures 3/5/6/7 directly.
#
# SIATECCompressSegment was the best-scoring variant in Meredith's own Table 1
# (establishment F1 0.78 on the Beethoven sonata), so it is the headline number
# to compare against.
#
#   ours (5-note windows) : Est 0.776 / Occ 0.344 / 3L 0.354, 24/26 non-zero
#   VMO baseline          : Est 0.510 / Occ 0.136 / 3L 0.133, 21/26
#
# Memory is generous because the vector table is O(n^2): the largest piece
# (Bach-wtc2f16, 1662 notes) yields ~1.4M difference vectors.

set -euo pipefail

WORKDIR=/home/jhenson3/transformations/pitch_transformations
OUT=/scratch/jhenson3/analysis_out/pattern_recognition/baseline_siatec
mkdir -p "$OUT"

module load gcc
source ~/RAModel/.venv/bin/activate

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export SIA_MIN_POINTS=3
# 0 = uncapped. A 4000 cap truncated by pattern SIZE before the quality sort and
# inverted the paper's variant ordering (Segment lost to plain); uncapped it
# recovers it. Verified separately on a synthetic point set: a planted 4-note
# motif at 3 known translations is recovered as one TEC with 3 translators.
export SIA_MAX_MTPS=0
export SIA_VARIANTS="plain,segment,bb"

cd "$OUT"
python "$WORKDIR/baseline_siatec.py" 2>&1 | grep -v "mxl timing"

echo
echo "ALL DONE -- results in $OUT"
