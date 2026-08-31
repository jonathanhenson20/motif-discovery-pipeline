#!/bin/bash
#SBATCH --job-name=cl_3songs
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_3songs_%j.log

source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/3songs
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/3songs \
    --epochs 10 \
    --batch-size 32 \
    --num-workers 4 \
    --max-songs-per-dataset 3
