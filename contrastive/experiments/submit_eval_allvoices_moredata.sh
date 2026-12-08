#!/bin/bash
#SBATCH --job-name=eval_av_md
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_eval_av_md_%j.log
#
# Discovery + retrieval (shared-budget and isolated) for the two poly_diatonic
# follow-up checkpoints (jobs 31489243 "allvoices", 31489245
# "poly_diatonic_moredata"), both completed clean (25/25 epochs). Registered
# in encoding_context_compare.py as "allvoices"/"poly_diatonic_moredata".
# Same evaluate_pattern_retrieval.py / discover_ours.py pipeline as
# submit_eval_poly_diatonic.sh.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle

CFG="$EVAL_ROOT/checkpoints/tismir/config.yaml"

cd "$EVAL_ROOT/code"

declare -A CKPTS=(
  [allvoices]="/home/jhenson3/contrastive/runs/40songs_allvoices/backbone_finetuned.ckpt"
  [poly_diatonic_moredata]="/home/jhenson3/contrastive/runs/40songs_poly_diatonic_moredata/backbone_finetuned.ckpt"
)

for name in allvoices poly_diatonic_moredata; do
  echo "=== retrieval (shared-budget): $name ==="
  python evaluate_pattern_retrieval.py \
      --checkpoint "${CKPTS[$name]}" \
      --cfg "$CFG" \
      --output_dir "results/retrieval/patterngraph_${name}"

  echo "=== retrieval (isolated): $name ==="
  python evaluate_pattern_retrieval.py \
      --checkpoint "${CKPTS[$name]}" \
      --cfg "$CFG" \
      --isolated \
      --output_dir "results/retrieval/patterngraph_${name}_isolated"
done

echo "=== discovery ==="
ENC_CKPTS=allvoices,poly_diatonic_moredata python discover_ours.py
