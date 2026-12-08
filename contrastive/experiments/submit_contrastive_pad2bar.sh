#!/bin/bash
#SBATCH --job-name=cl_pad2bar
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_pad2bar_%j.log
#
# Extends the pad1beat/pad1bar sweep to 2 bars of context on each side.
# pad1bar (0.312 Occ-F, 0.298 Note F1 -- worse than pad1beat and close to or
# below the no-CL baseline on most columns) already suggested MORE padding
# makes things worse, not better -- this checks whether that trend continues
# or reverses at an even wider context. Same recipe otherwise (hard
# negatives, attention pool, backbone-lr-scale 0.3, 40-song cap).

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16

OUT=~/contrastive/runs/40songs_pad2bar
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
    --pad-bars 2.0 \
    --save-every-n-epochs 5
