#!/bin/bash
#SBATCH --job-name=cl_rl_v25
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_rl_v25_%j.log
#
# 2026-11-12: v25's exact recipe (window CL + note-correspondence loss,
# Stage B -- see submit_contrastive_v25_noteloss_cpu.sh), but fine-tuning
# mentor's NEW RL_h10v10 backbone (REINFORCE edge selection, h10/v10
# windows) instead of the hardcoded tismir backbone -- via --pretrain-dir,
# which train_contrastive.py's load_backbone() already supports. RL_h10v10
# ships its own config.yaml in the same directory as its single *.ckpt, so
# no --edge-k-top-override needed.
#
# 2026-11-13: dropped --exclude-transforms di_pa/ci_pa/fr_seq/fr_single/
# rt_ra/pr/ci -- those names are from the pre-v27 transform pool and no
# longer exist in dataset.py (v27, 2026-08-30, replaced the whole pool;
# only 'ci' survived). First submission crashed instantly on argparse
# error before training started. None of the other rl_h10v10_* recipes
# exclude anything, so just use the modern 11-transform pool as-is.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16

OUT=~/contrastive/runs/rl_h10v10_v25noteloss
mkdir -p "$OUT"

python ~/contrastive/train_contrastive.py \
    --out-dir "$OUT" \
    --pretrain-dir /gpfs/fs2/scratch/jhenson3/local_eval_bundle/checkpoints/RL_h10v10 \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.3 \
    --hard-negatives \
    --pool attention \
    --note-loss-weight 1.0

echo "training done -- submitting eval"
sbatch /home/jhenson3/contrastive/submit_eval_rl_h10v10_v25noteloss.sh
