#!/bin/bash
#SBATCH --job-name=cl_padcrop_iso
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_padcrop_isolated_%j.log
#
# Clean single-variable isolation of pad_crop's effect, requested after
# weighted_padcrop (0.335 Occ-F) and relevant_padcrop (0.343) both beat their
# no-pad baselines by a lot more than the weighted-sampling or dataset-
# relevance variables did alone. This is EXACTLY notewin_v2's recipe (full 9
# datasets, flat (2..9) sampling, Occ-F 0.320) with note_pad_fraction=0.5 /
# note_pad_mode=transform_crop added and nothing else changed -- isolates
# pad_crop's own effect with no second variable riding along.

set -euo pipefail
module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16

OUT=~/contrastive/runs/40songs_padcrop_isolated
mkdir -p "$OUT"

python ~/contrastive/train_contrastive.py \
    --out-dir "$OUT" \
    --epochs 25 --batch-size 128 --num-workers 4 --max-songs-per-dataset 40 \
    --backbone-lr-scale 0.3 --hard-negatives --pool attention \
    --window-unit notes \
    --note-pad-fraction 0.5 --note-pad-mode transform_crop \
    --save-every-n-epochs 5
