#!/bin/bash
#SBATCH --job-name=spectral
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=8:00:00
#SBATCH --array=0-3
#SBATCH --output=/scratch/jhenson3/analysis_out/pattern_recognition/slurm_spectral_%A_%a.log
# NOTE: --output must point at a directory that ALREADY exists.
#
# Spectral clustering for discovery (spectral_discovery.py), 26-piece set.
# Array task = (checkpoint x mode), so the four sweeps run in parallel:
#   0 tismir/win   1 tismir/lap   2 weighted_padcrop/win   3 weighted_padcrop/lap
#   win -- kNN spectral clustering as a drop-in for Otsu + average linkage on
#          1-note and 5-note windows; "otsu" rows are the in-run control.
#   lap -- McFee & Ellis Laplacian segmentation on per-note embeddings
#          (segmentation + clustering in one step); compare to DP best 0.302.

set -euo pipefail

CKPTS=(tismir tismir weighted_padcrop weighted_padcrop)
MODES=(win lap win lap)
export SPEC_CKPTS=${CKPTS[$SLURM_ARRAY_TASK_ID]}
export SPEC_MODES=${MODES[$SLURM_ARRAY_TASK_ID]}

WORKDIR=/home/jhenson3/transformations/pitch_transformations
OUT=/scratch/jhenson3/analysis_out/pattern_recognition/spectral_discovery/${SPEC_CKPTS}_${SPEC_MODES}
mkdir -p "$OUT"
export SPEC_OUT_DIR="$OUT"

module load gcc
source ~/RAModel/.venv/bin/activate

# torch stays single-threaded (SPEC_NUM_THREADS=1); BLAS gets the cores for
# the dense eigh / k-means
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

cd "$OUT"
python "$WORKDIR/spectral_discovery.py" 2>&1 | grep -v "mxl timing"

echo
echo "ALL DONE -- results in $OUT"
