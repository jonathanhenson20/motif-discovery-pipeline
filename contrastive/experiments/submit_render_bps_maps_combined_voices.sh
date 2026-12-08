#!/bin/bash
#SBATCH --job-name=render_combvc
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_render_combvc_%j.log
#
# Regenerates EVERY BPS pattern-map set with --combine-voices (all voices
# overlaid into ONE lane per row, not split into separate per-part lanes --
# BPS is two-hand piano and the user does not want tracks separated at all).
# Also adds retrieval_bps_by_checkpoint, which was missing before (only the
# threshold-sweep retrieval maps existed; no general per-checkpoint set).

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle

cd "$EVAL_ROOT/code"

echo "=== discovery_bps_by_checkpoint (combined voices) ==="
declare -A DISC_METHODS=(
  ["moemb_frozen"]="results/discovery_bps_fold0/moemb/discovery_patterns.json"
  ["moemb_cl"]="results/discovery_bps_fold0/moemb_cl/discovery_patterns.json"
  ["patterngraph_tismir"]="results/discovery_bps/tismir/discovery_patterns.json"
  ["patterngraph_v28"]="results/discovery_bps/v28/discovery_patterns.json"
  ["m2bert_frozen_1note"]="results/discovery_bps/m2bert_frozen/discovery_patterns.json"
  ["m2bert_frozen_5note"]="results/discovery_bps_5note/m2bert_frozen/discovery_patterns.json"
  ["m2bert_cl_5note"]="results/discovery_bps_5note/m2bert_cl/discovery_patterns.json"
)
for name in "${!DISC_METHODS[@]}"; do
  echo "--- $name ---"
  python render_pattern_maps.py discovery \
      --out-dir "maps/discovery_bps_by_checkpoint/$name" \
      --methods "$name=${DISC_METHODS[$name]}" \
      --combine-voices
done

echo
echo "=== discovery_bps_combined (combined voices, all 7 methods in one figure per piece) ==="
python render_pattern_maps.py discovery \
    --out-dir maps/discovery_bps_combined \
    --combine-voices \
    --methods \
      "MoEmb (frozen)=results/discovery_bps_fold0/moemb/discovery_patterns.json" \
      "MoEmb (after CL)=results/discovery_bps_fold0/moemb_cl/discovery_patterns.json" \
      "PatternGraph tismir=results/discovery_bps/tismir/discovery_patterns.json" \
      "PatternGraph v28=results/discovery_bps/v28/discovery_patterns.json" \
      "M2BERT frozen=results/discovery_bps/m2bert_frozen/discovery_patterns.json" \
      "M2BERT frozen (5-note)=results/discovery_bps_5note/m2bert_frozen/discovery_patterns.json" \
      "M2BERT after CL (5-note)=results/discovery_bps_5note/m2bert_cl/discovery_patterns.json"

echo
echo "=== retrieval_bps_threshold (combined voices, 7-point threshold sweep) ==="
python render_pattern_maps.py retrieval \
    --out-dir maps/retrieval_bps_threshold \
    --combine-voices \
    --runs \
      "tismir thr 0.1=results/retrieval/bps_patterngraph_tismir_isolated_thr01/retrieval_metrics.json" \
      "tismir thr 0.2=results/retrieval/bps_patterngraph_tismir_isolated_thr02/retrieval_metrics.json" \
      "tismir thr 0.3=results/retrieval/bps_patterngraph_tismir_isolated_thr03/retrieval_metrics.json" \
      "tismir thr 0.4=results/retrieval/bps_patterngraph_tismir_isolated_thr04/retrieval_metrics.json" \
      "tismir thr 0.5=results/retrieval/bps_patterngraph_tismir_isolated/retrieval_metrics.json" \
      "tismir thr 0.6=results/retrieval/bps_patterngraph_tismir_isolated_thr06/retrieval_metrics.json" \
      "tismir thr 0.7=results/retrieval/bps_patterngraph_tismir_isolated_thr07/retrieval_metrics.json"

echo
echo "=== retrieval_bps_by_checkpoint (NEW, combined voices, single-pattern/isolated) ==="
declare -A RETR_METHODS=(
  ["patterngraph_tismir"]="results/retrieval/bps_patterngraph_tismir_isolated/retrieval_metrics.json"
  ["patterngraph_v25"]="results/retrieval/bps_patterngraph_v25_isolated/retrieval_metrics.json"
  ["patterngraph_v28"]="results/retrieval/bps_patterngraph_v28_isolated/retrieval_metrics.json"
  ["patterngraph_weighted_padcrop"]="results/retrieval/bps_patterngraph_weighted_padcrop_isolated/retrieval_metrics.json"
  ["patterngraph_relevant_padcrop"]="results/retrieval/bps_patterngraph_relevant_padcrop_isolated/retrieval_metrics.json"
  ["m2bert_frozen"]="results/retrieval/bps_m2bert_frozen_isolated/retrieval_metrics.json"
  ["m2bert_cl"]="results/retrieval/bps_m2bert_cl_isolated/retrieval_metrics.json"
  ["moemb_frozen"]="results/retrieval/bps_moemb_fold0_isolated/retrieval_metrics.json"
  ["moemb_cl"]="results/retrieval/bps_moemb_cl_fold0_isolated/retrieval_metrics.json"
)
for name in "${!RETR_METHODS[@]}"; do
  echo "--- $name ---"
  python render_pattern_maps.py retrieval \
      --out-dir "maps/retrieval_bps_by_checkpoint/$name" \
      --runs "$name=${RETR_METHODS[$name]}" \
      --combine-voices
done

echo
echo "ALL DONE"
