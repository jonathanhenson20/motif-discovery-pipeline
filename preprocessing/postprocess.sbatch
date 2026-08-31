#!/bin/bash
#SBATCH --job-name=postprocess
#SBATCH --partition=standard
#SBATCH --output=/home/jhenson3/runs/postprocess_%j.out
#SBATCH --error=/home/jhenson3/runs/postprocess_%j.err
#SBATCH --time=24:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=2

source /home/jhenson3/RAModel/.venv/bin/activate

python /home/jhenson3/preprocessing/postprocess_datasets.py \
    --datasets_dir /scratch/jhenson3/datasets
