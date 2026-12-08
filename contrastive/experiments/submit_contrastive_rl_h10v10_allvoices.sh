#!/bin/bash
#SBATCH --job-name=cl_rl_av
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_rl_av_%j.log
#
# 2026-11-12: allvoices' exact recipe (keep-all-voices against the full
# 9-dataset pool, no diatonic restriction -- see
# submit_contrastive_allvoices_9ds.sh), fine-tuning mentor's new RL_h10v10
# backbone via --pretrain-dir instead of the hardcoded tismir one.

set -euo pipefail
module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
export PYTHONUNBUFFERED=1

OUT=~/contrastive/runs/rl_h10v10_allvoices
mkdir -p "$OUT"

python ~/contrastive/train_contrastive.py \
    --out-dir "$OUT" \
    --pretrain-dir /gpfs/fs2/scratch/jhenson3/local_eval_bundle/checkpoints/RL_h10v10 \
    --epochs 25 --batch-size 128 --num-workers 4 --max-songs-per-dataset 40 \
    --backbone-lr-scale 0.3 --hard-negatives --pool attention \
    --window-unit notes --n-notes-weighted \
    --note-pad-fraction 0.5 --note-pad-mode transform_crop \
    --keep-all-voices \
    --save-every-n-epochs 5

echo "training done -- submitting eval"
sbatch /home/jhenson3/contrastive/submit_eval_rl_h10v10_allvoices.sh
