#!/bin/bash
#SBATCH --job-name=render_bps_sep
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_render_bps_sep_%j.log
#
# Per-checkpoint discovery maps (one folder per method, NOT the combined
# multi-row comparison from submit_render_bps_maps.sh/round2) -- same
# render_pattern_maps.py discovery mode, just called once per method with a
# single-entry --methods list and its own --out-dir, since the CLI already
# supports this with no code change needed.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle

cd "$EVAL_ROOT/code"

declare -A METHODS=(
  ["moemb_frozen"]="results/discovery_bps_fold0/moemb/discovery_patterns.json"
  ["moemb_cl"]="results/discovery_bps_fold0/moemb_cl/discovery_patterns.json"
  ["patterngraph_tismir"]="results/discovery_bps/tismir/discovery_patterns.json"
  ["patterngraph_v28"]="results/discovery_bps/v28/discovery_patterns.json"
  ["m2bert_frozen_1note"]="results/discovery_bps/m2bert_frozen/discovery_patterns.json"
  ["m2bert_frozen_5note"]="results/discovery_bps_5note/m2bert_frozen/discovery_patterns.json"
  ["m2bert_cl_5note"]="results/discovery_bps_5note/m2bert_cl/discovery_patterns.json"
)

for name in "${!METHODS[@]}"; do
  echo "=== $name ==="
  python render_pattern_maps.py discovery \
      --out-dir "maps/discovery_bps_by_checkpoint/$name" \
      --methods "$name=${METHODS[$name]}"
done

echo "wrote per-checkpoint PNGs under $EVAL_ROOT/code/maps/discovery_bps_by_checkpoint/<name>/"
