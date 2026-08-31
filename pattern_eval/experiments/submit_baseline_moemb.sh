#!/bin/bash
#SBATCH --job-name=bl_moemb
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#SBATCH --output=/scratch/jhenson3/analysis_out/pattern_recognition/slurm_bl_moemb_%j.log
# NOTE: --output must point at a directory that ALREADY exists.
#
# BASELINE 5: MoEmb (Wang, Lin & Su, TASLP 2026), "Learning Motif-centric
# Representations for Motive Discovery and Structure Similarity in Symbolic
# Music Data." Three chained M2BERT-based models, all SUPERVISED on BPS-motif
# (fold-0 checkpoints only of their released 5-fold CV -- disclosed
# simplification, same pattern as the M2BERT baseline's single checkpoint):
#
#   MNID       per-note motif/filler classification (filters accompaniment)
#   boundary   per-note start/end classification -> occurrence spans
#              reconstructed from start-flagged -> next end-flagged note
#   MoEmb      per-note 64-d motif embedding
#
# Occurrence spans are pooled to one embedding each and clustered with OUR OWN
# Otsu-threshold + average-linkage discovery algorithm -- the same downstream
# method applied to every other checkpoint in this project, isolating "their
# representation vs ours" rather than reproducing their own bespoke
# motif_discovery_MoEmb.py (hardcoded to BPS's file layout, same issue as
# their inference scripts).
#
# Setup: repo at /scratch/jhenson3/baselines/MoEmb-main, fold-0 checkpoints at
# /scratch/jhenson3/baselines/moemb_ckpt/{mnid_0,boundary_0,contrast_0}.ckpt
# (downloaded via the LFS media endpoint -- same gotcha as M2BERT: the plain
# raw.githubusercontent.com URL returns a pointer file, not the model).
# Each model takes ~70s to construct/load on CPU (ModernBERT-12-layer) --
# three sequential loads is the dominant fixed cost, not per-piece inference.
#
# Numbers to beat: ours 5-note windows Occ 0.344 (24/26) | SIATEC-BB 0.296 |
# M2BERT 0.108 | VMO 0.136 | SW-intervals (Zhu et al.) 0.095.

set -euo pipefail

WORKDIR=/home/jhenson3/transformations/pitch_transformations
OUT=/scratch/jhenson3/analysis_out/pattern_recognition/baseline_moemb
mkdir -p "$OUT"

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

export MOEMB_TMP_DIR="$OUT/csv_tmp"
mkdir -p "$MOEMB_TMP_DIR"

cd "$OUT"
python "$WORKDIR/baseline_moemb.py" 2>&1 | grep -v "mxl timing"

echo
echo "ALL DONE -- results in $OUT"
