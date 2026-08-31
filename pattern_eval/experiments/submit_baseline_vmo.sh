#!/bin/bash
#SBATCH --job-name=bl_vmo
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=2:00:00
#SBATCH --output=/scratch/jhenson3/analysis_out/pattern_recognition/slurm_bl_vmo_%j.log
# NOTE: --output must point at a directory that ALREADY exists.
#
# BASELINE 1 of 3: Variable Markov Oracle (Wang & Dubnov), factor-oracle
# pattern discovery over the note sequence. No model, no GPU.
#
#   representations : pitch | interval | contour | ivl_dur
#   min length      : 2 | 3 | 4 | 6
#
# Scored through the same mir_eval.pattern path as our own results, so the
# numbers are directly comparable. Ours (5-note fixed windows, pretrain):
# Est 0.776 / Occ 0.344 / 3L 0.354, 24/26 pieces non-zero.
#
# vmo 0.30.5 installed into ~/RAModel/.venv (declares no dependencies, so it
# cannot disturb the training environment).

set -euo pipefail

WORKDIR=/home/jhenson3/transformations/pitch_transformations
OUT=/scratch/jhenson3/analysis_out/pattern_recognition/baseline_vmo
mkdir -p "$OUT"

module load gcc
source ~/RAModel/.venv/bin/activate

export VMO_REPRS="pitch,interval,contour,ivl_dur"
export VMO_LOWERS="2,3,4,6"
export VMO_FLAG=f

cd "$OUT"
python "$WORKDIR/baseline_vmo.py" 2>&1 | grep -v "mxl timing"

echo
echo "ALL DONE -- results in $OUT"
