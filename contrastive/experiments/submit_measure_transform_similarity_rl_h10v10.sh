#!/bin/bash
#SBATCH --job-name=meas_sim_rl
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_meas_sim_rl_%j.log
#
# 2026-11-13: measures the RL_h10v10 backbone's own per-transform anchor/
# positive cosine similarity (see measure_transform_similarity.py), builds a
# {transform: weight} table from it (build_weight_table.py), then launches
# weighted_padcrop fine-tuning WITH that table (--transform-weight-table) as
# a direct A/B test against the existing flat-InfoNCE rl_h10v10_
# weighted_padcrop result already in rl_h10v10_results.csv (26-piece shared
# Hard F1 0.4813 vs raw backbone 0.4717 -- the small gain this is trying to
# improve on).

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

cd ~/contrastive

echo "=== measuring per-transform similarity, RL_h10v10 backbone ==="
python measure_transform_similarity.py \
    --pretrain-dir /gpfs/fs2/scratch/jhenson3/local_eval_bundle/checkpoints/RL_h10v10 \
    --out ~/contrastive/sim_rl_h10v10.json

echo
echo "=== building weight table ==="
python build_weight_table.py --in ~/contrastive/sim_rl_h10v10.json \
    --out ~/contrastive/weights_rl_h10v10.json

echo
echo "measurement done -- submitting weighted CL training"
sbatch /home/jhenson3/contrastive/submit_contrastive_rl_h10v10_weighted_padcrop_hier.sh
