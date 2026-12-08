#!/bin/bash
#SBATCH --job-name=moemb_cl
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_moemb_cl_%j.log
#
# First real contrastive fine-tuning run for MoEmb's embedding head.
# Smoke-tested clean (job 31462892: 1 epoch, 2 songs/dataset, no errors,
# backbone saved successfully). Same 40-song-cap/25-epoch convention as
# every other checkpoint this session; backbone-lr-scale left at
# train_contrastive_m2bert.py's own conservative default (0.1, not
# PatternGraph's more aggressive 0.3) since MoEmb's backbone is already
# heavily supervised-fine-tuned for this exact task -- a gentler touch for
# a first real run, not yet tuned against real downstream numbers.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16

OUT=~/contrastive/runs_moemb/40songs_cl
mkdir -p "$OUT"

python ~/contrastive/train_contrastive_moemb.py \
    --out-dir "$OUT" \
    --epochs 25 \
    --batch-size 32 \
    --max-songs-per-dataset 40 \
    --num-workers 0 \
    --save-every-n-epochs 5
