#!/bin/bash
#SBATCH --job-name=render_thr_maps
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_render_thr_maps_%j.log
#
# Retrieval maps (ground truth vs. retrieved spans, solid=TP hatched=FP) for
# PatternGraph tismir on BPS at --overlap-threshold 0.5 (default) vs 0.3 --
# the 0.3 run showed a ~32% relative Hard-F1 jump (0.295->0.390), and before
# trusting that as a real improvement rather than just a loosened bookkeeping
# bar, we want to SEE whether the extra matches at 0.3 look like genuine
# (if imperfect) motif retrievals or near-miss garbage that only counts
# because the note-set overlap requirement got weaker.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle

cd "$EVAL_ROOT/code"

# NOTE (bug fixed here): _split() in render_pattern_maps.py splits each
# "LABEL=PATH" argument on its FIRST "=" -- a label containing "thr=0.5"
# collided with that same delimiter and silently produced a garbled path
# (confirmed: job 31489501 crashed with FileNotFoundError on
# "0.5)=results/retrieval/..."). Renamed labels to avoid "=" entirely.
# Also now includes the full sweep (thr01/02/04/06/07), not just 0.3/0.5.
python render_pattern_maps.py retrieval \
    --out-dir maps/retrieval_bps_threshold \
    --runs \
      "tismir thr 0.1=results/retrieval/bps_patterngraph_tismir_isolated_thr01/retrieval_metrics.json" \
      "tismir thr 0.2=results/retrieval/bps_patterngraph_tismir_isolated_thr02/retrieval_metrics.json" \
      "tismir thr 0.3=results/retrieval/bps_patterngraph_tismir_isolated_thr03/retrieval_metrics.json" \
      "tismir thr 0.4=results/retrieval/bps_patterngraph_tismir_isolated_thr04/retrieval_metrics.json" \
      "tismir thr 0.5=results/retrieval/bps_patterngraph_tismir_isolated/retrieval_metrics.json" \
      "tismir thr 0.6=results/retrieval/bps_patterngraph_tismir_isolated_thr06/retrieval_metrics.json" \
      "tismir thr 0.7=results/retrieval/bps_patterngraph_tismir_isolated_thr07/retrieval_metrics.json"

echo "wrote PNGs to $EVAL_ROOT/code/maps/retrieval_bps_threshold/"
