#!/bin/bash
# Regenerate feature tSNE plots for all datasets at 1/2/4-bar.
# Embeddings already exist (features/<dataset>_<bars>bar/embeddings.npy), so this
# only re-runs the plotting step with the updated viz_features.py (per-transform
# marker shapes + full transform legend + top-15 piece legend).
#
#   sbatch viz_features_grid.sbatch
#
#SBATCH --job-name=pg_vizfeat
#SBATCH --account=nsfmlw2026
#SBATCH --partition=standard
#SBATCH --array=0-3
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/clabian2/URPattern-Dataset/code/slurm/logs/vizfeat_%A_%a.out
#SBATCH --error=/scratch/clabian2/URPattern-Dataset/code/slurm/logs/vizfeat_%A_%a.out

set -euo pipefail
export PYTHONUNBUFFERED=1

DATASETS=(cocopops essen nottingham)
DATASET="${DATASETS[$SLURM_ARRAY_TASK_ID]}"
PY=/scratch/clabian2/conda-envs/ramodel/bin/python3
CODE=/scratch/clabian2/URPattern-Dataset/code

echo "host=$(hostname) task=${SLURM_ARRAY_TASK_ID} dataset=${DATASET} start=$(date)"
cd "$CODE"

BARS_LIST="${BARS_LIST:-1 2 4}"
for BARS in $BARS_LIST; do
    echo "--- viz_features ${DATASET} ${BARS}-bar ---"
    srun "$PY" viz_features.py \
        --dataset "$DATASET" \
        --chunk-bars "$BARS" \
        --method tsne \
        --seed 0
done

echo "done ${DATASET} end=$(date)"
