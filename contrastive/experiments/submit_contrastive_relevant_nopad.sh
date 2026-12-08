#!/bin/bash
#SBATCH --job-name=cl_rel_nopad
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_relevant_nopad_%j.log
#
# Dataset-relevance ablation (2026-10-13): drops cmad/cocopops/essen/bimmuda
# (--datasets relevant -> bachchorales, barbershop, melodyhub,
# pop909_official_train, urmp), judged less stylistically close to
# URPattern's classical/art-music repertoire. Flat (2..9) note windows (NOT
# weighted) to isolate the dataset variable cleanly from the weighting
# question tested separately. No padding.

set -euo pipefail
module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16

OUT=~/contrastive/runs/40songs_relevant_nopad
mkdir -p "$OUT"

python ~/contrastive/train_contrastive.py \
    --out-dir "$OUT" \
    --epochs 25 --batch-size 128 --num-workers 4 --max-songs-per-dataset 40 \
    --backbone-lr-scale 0.3 --hard-negatives --pool attention \
    --window-unit notes --datasets relevant \
    --save-every-n-epochs 5
