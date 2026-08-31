#!/bin/bash
#SBATCH --job-name=pg_demos
#SBATCH --account=nsfmlw2026
#SBATCH --partition=standard
#SBATCH --array=0-3
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/clabian2/URPattern-Dataset/code/slurm/logs/demos_%A_%a.out
#SBATCH --error=/scratch/clabian2/URPattern-Dataset/code/slurm/logs/demos_%A_%a.out

set -euo pipefail

module load ffmpeg/4.1.1

export PYTHONUNBUFFERED=1
DATASETS=(cocopops essen nottingham)
DATASET="${DATASETS[$SLURM_ARRAY_TASK_ID]}"

PY=/scratch/clabian2/conda-envs/ramodel/bin/python3
CODE=/scratch/clabian2/URPattern-Dataset/code
NUM_PATTERNS=1
SEED=0

echo "host=$(hostname) task=${SLURM_ARRAY_TASK_ID} dataset=${DATASET} num=${NUM_PATTERNS} start=$(date)"
cd "$CODE"

srun "$PY" viz_transform_media.py \
    --dataset "$DATASET" \
    --num "$NUM_PATTERNS" \
    --chunk-bars 4 \
    --seed "$SEED" \
    --clean-dataset \
    --ffmpeg "$(which ffmpeg)"

echo "done ${DATASET} end=$(date)"
