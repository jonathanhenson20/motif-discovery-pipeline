#!/bin/bash
#SBATCH --job-name=oracle_bnd
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-1
#SBATCH --output=/scratch/jhenson3/analysis_out/pattern_recognition/slurm_oracle_bnd_%A_%a.log
# NOTE: --output must point at a directory that ALREADY exists.
#
# oracle_boundaries.py: is segmentation the bottleneck? Fixed 5/8-note windows
# vs the annotated occurrences as windows (perfect boundaries), with our
# pooled-cosine + Otsu grouping vs perfect grouping. tismir only.
#   0  urpattern (26-piece qualifying set)
#   1  bps       (32 pieces, hyu56 fixed BPS-Motif upload)

set -euo pipefail

DATASETS=(urpattern bps)
export SPEC_DATASET=${DATASETS[$SLURM_ARRAY_TASK_ID]}
export SPEC_CKPTS=tismir
export OR_WIN_NOTES="5,8"

WORKDIR=/home/jhenson3/transformations/pitch_transformations
OUT=/scratch/jhenson3/analysis_out/pattern_recognition/oracle_boundaries/${SPEC_DATASET}_${SPEC_CKPTS}
mkdir -p "$OUT"
export SPEC_OUT_DIR="$OUT"

module load gcc
source ~/RAModel/.venv/bin/activate

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

cd "$OUT"
python "$WORKDIR/oracle_boundaries.py" 2>&1 | grep --line-buffered -v "mxl timing"

echo
echo "ALL DONE -- results in $OUT"
