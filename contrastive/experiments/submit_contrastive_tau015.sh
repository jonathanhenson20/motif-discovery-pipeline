#!/bin/bash
#SBATCH --job-name=cl_3songs_tau015
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_3songs_tau015_%j.log

module load gcc

source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/3songs_tau015
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/3songs_tau015 \
    --epochs 10 \
    --batch-size 32 \
    --num-workers 4 \
    --max-songs-per-dataset 3 \
    --tau 0.15
