#!/bin/bash
#SBATCH --job-name=eval_round3
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_eval_round3_%j.log
#
# Discovery + retrieval for all 6 of the 2026-10-13 weighted/dataset-
# relevance/padding-mode checkpoints. Registry already updated
# (encoding_context_compare.py) to point directly at
# ~/contrastive/runs/40songs_<name>/backbone_finetuned.ckpt.
#
# cwd is code/ this time (not bundle root) -- that's the real convention,
# confirmed the hard way in eval_round2 (its output landed at bundle-root
# results/ and had to be moved into code/results/ by hand afterward).

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle

cd "$EVAL_ROOT/code"

echo "=== discovery (all 6 checkpoints) ==="
ENC_CKPTS=weighted_nopad,weighted_padreal,weighted_padcrop,relevant_nopad,relevant_padreal,relevant_padcrop python discover_ours.py

for name in weighted_nopad weighted_padreal weighted_padcrop relevant_nopad relevant_padreal relevant_padcrop; do
  echo "=== retrieval: $name ==="
  python evaluate_pattern_retrieval.py \
      --checkpoint "/home/jhenson3/contrastive/runs/40songs_${name}/backbone_finetuned.ckpt" \
      --cfg "$EVAL_ROOT/checkpoints/tismir/config.yaml" \
      --output_dir "results/retrieval/patterngraph_${name}"
done
