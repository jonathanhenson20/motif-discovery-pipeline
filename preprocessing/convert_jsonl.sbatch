#!/bin/bash
#SBATCH --job-name=convert_jsonl
#SBATCH --partition=standard
#SBATCH --output=/home/jhenson3/runs/convert_jsonl_%j.out
#SBATCH --error=/home/jhenson3/runs/convert_jsonl_%j.err
#SBATCH --time=4:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=2

source /home/jhenson3/RAModel/.venv/bin/activate

python /home/jhenson3/preprocessing/convert_to_jsonl.py \
    --datasets_dir /scratch/jhenson3/datasets
