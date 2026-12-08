#!/bin/bash
#SBATCH --job-name=cl_rl_pd
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_rl_pd_%j.log
#
# 2026-11-12: poly_diatonic's exact recipe (keep-all-voices + diatonic-only
# transforms, 5-dataset polyphonic pool -- see
# submit_contrastive_polyphonic_diatonic.sh), fine-tuning mentor's new
# RL_h10v10 backbone via --pretrain-dir instead of the hardcoded tismir one.

set -euo pipefail
module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
export PYTHONUNBUFFERED=1

OUT=~/contrastive/runs/rl_h10v10_poly_diatonic
mkdir -p "$OUT"

python ~/contrastive/train_contrastive.py \
    --out-dir "$OUT" \
    --pretrain-dir /gpfs/fs2/scratch/jhenson3/local_eval_bundle/checkpoints/RL_h10v10 \
    --epochs 25 --batch-size 128 --num-workers 4 --max-songs-per-dataset 40 \
    --backbone-lr-scale 0.3 --hard-negatives --pool attention \
    --window-unit notes --n-notes-weighted \
    --note-pad-fraction 0.5 --note-pad-mode transform_crop \
    --datasets polyphonic --keep-all-voices --diatonic-only \
    --save-every-n-epochs 5

echo "training done -- submitting eval"
sbatch /home/jhenson3/contrastive/submit_eval_rl_h10v10_poly_diatonic.sh
