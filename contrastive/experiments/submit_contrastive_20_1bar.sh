#!/bin/bash
#SBATCH --job-name=cl_20songs_1bar
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_20songs_1bar_%j.log

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/20songs_1bar
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/20songs_1bar \
    --epochs 10 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 20 \
    --chunk-bars 1
