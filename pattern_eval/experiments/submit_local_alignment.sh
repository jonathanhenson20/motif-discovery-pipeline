#!/bin/bash
#SBATCH --job-name=local_align
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=6:00:00
#SBATCH --output=/scratch/jhenson3/analysis_out/pattern_recognition/slurm_local_align_%j.log
# NOTE: --output must point at a directory that ALREADY exists.
#
# Smith-Waterman motif discovery, two front-ends over one shared DP core:
#   embed  OUR METHOD  -- align the piece against itself over the note-EMBEDDING
#          similarity matrix (TISMIR checkpoint). Extents come from where each
#          local alignment starts and stops, not from a window grid.
#   zhu    BASELINE (Zhu et al., CMMR 2023) -- same DP over diatonic INTERVAL
#          sequences, no model. Third non-ML baseline after VMO/SIATECCompress.
#
# Unlike diagonal_extract.py's run-scanner, SW follows a match through
# insertions and deletions -- verified on a planted repeat containing an
# inserted note, which a fixed-offset diagonal cannot span.
#
# Parameter notes (tuned on Bach-Invention1, true occurrences ~7 notes):
#   gap MUST exceed |mismatch| or the DP gap-chains the entire piece into one
#   alignment (observed: a single [3..445]~[24..457] match swallowing everything).
#   mismatch=-1 gave median spans of 23 notes; -3 gives 7, matching ground truth.
#
# Numbers to beat: ours 5-note windows Est 0.776 / Occ 0.344 / 3L 0.354, 24/26.
# Stage A diagonal tracing reached Occ 0.263. VMO 0.136.

set -euo pipefail

WORKDIR=/home/jhenson3/transformations/pitch_transformations
OUT=/scratch/jhenson3/analysis_out/pattern_recognition/local_alignment
mkdir -p "$OUT"

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

export LA_MODES="embed,zhu"
export LA_GAPS="2.0,3.0,4.0"
export LA_MINSCORES="3,5,8"
export LA_MISMATCH=-3.0
export LA_MAX_ALIGN=2000
export LA_MASK_BAND=4

cd "$OUT"
python "$WORKDIR/local_alignment_compare.py" 2>&1 | grep -v "mxl timing"

echo
echo "ALL DONE -- results in $OUT"
