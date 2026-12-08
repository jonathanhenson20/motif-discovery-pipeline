#!/bin/bash
#SBATCH --job-name=nm_poolsky
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --array=0-1
#SBATCH --output=/scratch/jhenson3/analysis_out/pattern_recognition/slurm_nm_poolsky_%A_%a.log
# NOTE: --output must point at a directory that ALREADY exists.
#
# nearmiss_pool_discovery.py (follow-up to oracle_boundaries, 12/01):
#   A  near-miss oracle: does our similarity prefer the exact annotated extent
#      over the same occurrence shifted/trimmed/extended by 1-2 notes? +
#      length-bias diagnostic (does the model group by note count?)
#   B  candidate pool: every 3-12-note span, scored by how well it repeats
#      elsewhere (non-overlapping), non-max suppression, Otsu grouping.
#      No labels. Control fixed5|otsu + grouping-failure diagnostic.
#   0  urpattern (26)    1  bps (32)

set -euo pipefail

DATASETS=(urpattern bps)
export SPEC_DATASET=${DATASETS[$SLURM_ARRAY_TASK_ID]}
export SPEC_CKPTS=tismir
export NM_THREADS=$SLURM_CPUS_PER_TASK
export NM_PARTS=B        # pool + fixed5 control only (part A already done in 31652350)
export NM_SKYLINE=1      # skyline candidates only (job 31652350 predates this option)

WORKDIR=/home/jhenson3/transformations/pitch_transformations
OUT=/scratch/jhenson3/analysis_out/pattern_recognition/nearmiss_pool/${SPEC_DATASET}_${SPEC_CKPTS}_skyline
mkdir -p "$OUT"
export SPEC_OUT_DIR="$OUT"

module load gcc
source ~/RAModel/.venv/bin/activate

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

cd "$OUT"
python "$WORKDIR/nearmiss_pool_discovery.py" 2>&1 | grep --line-buffered -v "mxl timing"

echo
echo "ALL DONE -- results in $OUT"
