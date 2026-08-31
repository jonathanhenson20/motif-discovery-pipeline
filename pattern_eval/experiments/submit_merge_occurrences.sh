#!/bin/bash
#SBATCH --job-name=merge_occ
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/jhenson3/analysis_out/pattern_recognition/slurm_merge_occ_%j.log
# NOTE: this path must live in a directory that ALREADY exists -- slurm opens the
# log before the script body runs, so it cannot point inside the dir we mkdir below.
#
# Two CPU-only diagnostics, no model inference, no GPU.
#
# (1) merge_occurrences_test.py -- does Occ-F recover if consecutive
#     same-cluster windows are merged into ONE occurrence instead of being
#     emitted one-per-window? Reuses the cluster labels already in the
#     per-piece reports under clustering_algorithm_comparison_26pieces/fixed,
#     so no re-embedding is needed. The `per_window` row is a sanity check and
#     should reproduce the reports' existing Occ-F values.
#
#     Motivation: haydn-op77n1-03 has ARI 1.000 (perfect clustering) and
#     Occ-F 0.000; 6 of the 9 pieces with ARI>0.3 score Occ-F exactly 0.
#     mir_eval.pattern.occurrence_FPR thresholds at 0.75 cardinality overlap,
#     which a single 1-beat window cannot reach against a multi-beat
#     annotated occurrence.
#
# (2) degenerate_baselines.py -- trivial cluster labelings (singleton /
#     one_cluster / random / contiguous) scored through the same
#     mir_eval path, at 1/2/4-bar windows. The 1-beat version already ran:
#     trivial beat the trained model on Est-F on 26/26 pieces.

set -euo pipefail

WORKDIR=/home/jhenson3/transformations/pitch_transformations
OUT=/scratch/jhenson3/analysis_out/pattern_recognition/merge_occurrences
mkdir -p "$OUT"

module load gcc
source ~/RAModel/.venv/bin/activate

cd "$OUT"   # json lands straight in the output dir

echo "############ (1) MERGE TEST -- pretrain ############"
MERGE_CKPT=pretrain python "$WORKDIR/merge_occurrences_test.py" 2>&1 | grep -v "mxl timing"

echo
echo "############ (1b) MERGE TEST -- v19 fine-tuned ############"
MERGE_CKPT=v19 python "$WORKDIR/merge_occurrences_test.py" 2>&1 | grep -v "mxl timing"

for B in 1 2 4; do
  echo
  echo "############ (2) DEGENERATE BASELINES -- ${B}-bar windows ############"
  DEG_BAR_LEN=$B python "$WORKDIR/degenerate_baselines.py" 2>&1 | grep -v "mxl timing"
  mv -f degenerate_baselines_results.json "deg_${B}bar.json" 2>/dev/null || true
done

echo
echo "ALL DONE -- results in $OUT"
