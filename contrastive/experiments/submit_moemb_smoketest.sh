#!/bin/bash
#SBATCH --job-name=moemb_smoke
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_moemb_smoke_%j.log
#
# Smoke test for train_contrastive_moemb.py before committing to a full
# 25-epoch run: 1 epoch, 2 songs/dataset, small batch -- just confirms the
# whole chain works end-to-end (CP tokenization bridge, strict=True
# contrast_0.ckpt load into TokenClassification, backbone extraction,
# forward+backward+optimizer step) before spending real compute on it.
# Same pattern used to validate the original M2BERT CL pipeline.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

OUT=~/contrastive/runs_moemb/smoketest
mkdir -p "$OUT"

python ~/contrastive/train_contrastive_moemb.py \
    --out-dir "$OUT" \
    --epochs 1 \
    --batch-size 8 \
    --max-songs-per-dataset 2 \
    --num-workers 0
