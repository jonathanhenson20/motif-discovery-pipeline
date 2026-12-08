#!/bin/bash
#SBATCH --job-name=eval_round4
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_eval_round4_%j.log
#
# Discovery + retrieval for padcrop_isolated (fraction 0.5) and
# padcrop_frac025 (fraction 0.25) -- the clean single-variable pad_crop
# fraction sweep, no weighted/relevance variable riding along. Registry
# already updated (encoding_context_compare.py).

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle

cd "$EVAL_ROOT/code"

echo "=== discovery ==="
ENC_CKPTS=padcrop_isolated,padcrop_frac025 python discover_ours.py

for name in padcrop_isolated padcrop_frac025; do
  echo "=== retrieval: $name ==="
  python evaluate_pattern_retrieval.py \
      --checkpoint "/home/jhenson3/contrastive/runs/40songs_${name}/backbone_finetuned.ckpt" \
      --cfg "$EVAL_ROOT/checkpoints/tismir/config.yaml" \
      --output_dir "results/retrieval/patterngraph_${name}"
done
