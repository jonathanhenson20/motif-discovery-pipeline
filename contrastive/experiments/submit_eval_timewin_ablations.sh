#!/bin/bash
#SBATCH --job-name=eval_tw_abl
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_eval_tw_abl_%j.log
#
# Discovery + retrieval for the 4 timewin_v2-based ablations (2026-10-19):
# timewin_weighted, timewin_relevant, timewin_padreal, timewin_padcrop --
# each combines timewin_v2's time-window recipe with a lever that already
# helped on the note-count axis, now tested on the time axis for the first
# time. Registry already updated (encoding_context_compare.py). Same
# shared-budget (non-isolated) methodology as every prior checkpoint, so
# results land directly alongside the existing all_results_summary rows.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle

cd "$EVAL_ROOT/code"

echo "=== discovery ==="
ENC_CKPTS=timewin_weighted,timewin_relevant,timewin_padreal,timewin_padcrop python discover_ours.py

for name in timewin_weighted timewin_relevant timewin_padreal timewin_padcrop; do
  echo "=== retrieval: $name ==="
  python evaluate_pattern_retrieval.py \
      --checkpoint "/home/jhenson3/contrastive/runs/40songs_${name}/backbone_finetuned.ckpt" \
      --cfg "$EVAL_ROOT/checkpoints/tismir/config.yaml" \
      --output_dir "results/retrieval/patterngraph_${name}"
done
