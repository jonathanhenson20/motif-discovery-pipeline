#!/bin/bash
#SBATCH --job-name=cl_20songs_1bar_dpitch
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_20songs_1bar_dpitch_%j.log
#
# Same baseline config as submit_contrastive_20_1bar.sh (backbone-lr-scale=0.1,
# proj-hidden=256, epochs=10), but fine-tuned on top of the new pitch-diff-in-edges
# pretrain backbone (train_contrastive.py's CKPT_PATH now points there by default).

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/20songs_1bar_dpitch
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/20songs_1bar_dpitch \
    --epochs 10 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 20 \
    --chunk-bars 1
