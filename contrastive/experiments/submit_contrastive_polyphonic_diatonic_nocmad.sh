#!/bin/bash
#SBATCH --job-name=cl_poly_dia_nc
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_poly_dia_nocmad_%j.log
#
# Same as submit_contrastive_polyphonic_diatonic.sh (job 31487971), but
# drops cmad from the dataset list. That run crashed partway through epoch 0
# with "IndexError: index out of range in self" in the pitch node embedding
# -- cmad is the one polyphonic dataset with wildly variable, unusually high
# part counts (5-17, vs. 2-6 for bachchorales/barbershop/pop909_official_
# train/urmp), and the likely source of whatever produced the bad value.
# Root cause not yet fully confirmed (see diagnose_poly_crash.py /
# submit_diagnose_poly_crash.sh, run separately) -- this is the practical
# unblock, not a substitute for understanding why.
#
# --datasets is the explicit 4-dataset list directly (not a new named
# preset) since we don't yet know if omitting cmad is the permanent answer
# or just today's workaround.

set -euo pipefail
module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16

OUT=~/contrastive/runs/40songs_poly_diatonic_nocmad
mkdir -p "$OUT"

python ~/contrastive/train_contrastive.py \
    --out-dir "$OUT" \
    --epochs 25 --batch-size 128 --num-workers 4 --max-songs-per-dataset 40 \
    --backbone-lr-scale 0.3 --hard-negatives --pool attention \
    --window-unit notes --n-notes-weighted \
    --note-pad-fraction 0.5 --note-pad-mode transform_crop \
    --datasets bachchorales,barbershop,pop909_official_train,urmp \
    --keep-all-voices --diatonic-only \
    --save-every-n-epochs 5
