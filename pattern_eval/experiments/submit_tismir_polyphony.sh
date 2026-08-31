#!/bin/bash
#SBATCH --job-name=tismir_poly
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=3:00:00
#SBATCH --output=/scratch/jhenson3/analysis_out/pattern_recognition/slurm_tismir_poly_%j.log
# NOTE: --output must point at a directory that ALREADY exists.
#
# The 2026-08-22 TISMIR backbone (4bar-2beat-rhythm-pitch-top20) across all
# three voice-handling methods -- the comparison that matters most for this
# checkpoint, since its whole architectural change is about polyphony:
#
#   old: chain/vertical/temporal edges, max_dt=48 bins, is_vertical as one
#        fused feature among six
#   new: explicit HORIZONTAL (same-part, 4 bars = 292 bins) vs VERTICAL
#        (cross-part, 2 beats = 24 bins) edges, carried as a typed edge_kind
#        channel, with k_top_percent=0.2 instead of a fixed k_top=20
#
#   voices    : blended | concatenated | split
#   windows   : 5note | 1bar        (the two best from the window sweep)
#   encodings : per_window | whole_piece
#   format    : per_window          (merging is a dead end above 1-beat)
#
# REQUIRES RAModel on the ismir2026 branch. The old pretrain/v19 checkpoints
# CANNOT be included -- their configs declare is_vertical/drum_pair edge
# fields that the new build_candidates no longer produces. Compare against
# their recorded numbers instead: 5-note per_window concatenated,
# pretrain Est 0.774 / Occ 0.344 / 3L 0.354, 24/26 non-zero.
#
# NB blended is the one voicing where this checkpoint's vertical edges can
# actually fire; under concatenated and split the voices are separated, so
# edge_kind comes back all-zero and the vertical machinery is inert.

set -euo pipefail

WORKDIR=/home/jhenson3/transformations/pitch_transformations
OUT=/scratch/jhenson3/analysis_out/pattern_recognition/tismir_polyphony
mkdir -p "$OUT"

module load gcc
source ~/RAModel/.venv/bin/activate

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

export ENC_CKPTS="tismir"
export ENC_VOICES="blended,concatenated,split"
export ENC_WINDOWS="5note,1bar"
export ENC_ENCODINGS="per_window,whole_piece"
export ENC_FORMATS="per_window"

cd "$OUT"
python "$WORKDIR/encoding_context_compare.py" 2>&1 | grep -v "mxl timing"

echo
echo "ALL DONE -- results in $OUT"
