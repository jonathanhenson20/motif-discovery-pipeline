#!/bin/bash
#SBATCH --job-name=eval_iso_all
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_eval_iso_all_%j.log
#
# --isolated retrieval (single pattern retrieval, no cross-pattern budget/
# overlap competition) for all 13 remaining PatternGraph checkpoints, now
# that the mode is validated against tismir/v25 (both improved ~0.01-0.015
# F1 in isolation, consistent direction, ranking unchanged).

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle

cd "$EVAL_ROOT/code"

declare -A CKPTS=(
  [v28]="$EVAL_ROOT/checkpoints/v28/backbone_finetuned.ckpt"
  [notewin_v2]="/home/jhenson3/contrastive/runs/40songs_notewin_v2/backbone_finetuned.ckpt"
  [timewin_v2]="/home/jhenson3/contrastive/runs/40songs_timewin_v2/backbone_finetuned.ckpt"
  [pad1beat]="/home/jhenson3/contrastive/runs/40songs_pad1beat/backbone_finetuned.ckpt"
  [pad1bar]="/home/jhenson3/contrastive/runs/40songs_pad1bar/backbone_finetuned.ckpt"
  [weighted_nopad]="/home/jhenson3/contrastive/runs/40songs_weighted_nopad/backbone_finetuned.ckpt"
  [weighted_padreal]="/home/jhenson3/contrastive/runs/40songs_weighted_padreal/backbone_finetuned.ckpt"
  [weighted_padcrop]="/home/jhenson3/contrastive/runs/40songs_weighted_padcrop/backbone_finetuned.ckpt"
  [relevant_nopad]="/home/jhenson3/contrastive/runs/40songs_relevant_nopad/backbone_finetuned.ckpt"
  [relevant_padreal]="/home/jhenson3/contrastive/runs/40songs_relevant_padreal/backbone_finetuned.ckpt"
  [relevant_padcrop]="/home/jhenson3/contrastive/runs/40songs_relevant_padcrop/backbone_finetuned.ckpt"
  [padcrop_isolated]="/home/jhenson3/contrastive/runs/40songs_padcrop_isolated/backbone_finetuned.ckpt"
  [padcrop_frac025]="/home/jhenson3/contrastive/runs/40songs_padcrop_frac025/backbone_finetuned.ckpt"
)

for name in "${!CKPTS[@]}"; do
  echo "=== isolated retrieval: $name ==="
  python evaluate_pattern_retrieval.py \
      --checkpoint "${CKPTS[$name]}" \
      --cfg "$EVAL_ROOT/checkpoints/tismir/config.yaml" \
      --isolated \
      --output_dir "results/retrieval/patterngraph_${name}_isolated"
done
