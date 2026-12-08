#!/bin/bash
#SBATCH --job-name=cl_pad1bar
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_pad1bar_%j.log
#
# Padding "Version A", wider context: +/-1 BAR (scaled by each song's own
# bar length, takes priority over a fixed pad_beats) instead of +/-1 beat.
# Same CURRENT standard recipe as pad1beat's script (hard negatives,
# attention pool, backbone-lr-scale 0.3, 40-song cap) -- see that script's
# header comment for why this differs from the old v10 probe.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16

OUT=~/contrastive/runs/40songs_pad1bar
mkdir -p "$OUT"

python ~/contrastive/train_contrastive.py \
    --out-dir "$OUT" \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.3 \
    --hard-negatives \
    --pool attention \
    --pad-bars 1.0 \
    --save-every-n-epochs 5
