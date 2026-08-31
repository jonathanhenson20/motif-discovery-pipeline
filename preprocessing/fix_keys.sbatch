#!/bin/bash
#SBATCH --job-name=fix_keys
#SBATCH --partition=standard
#SBATCH --output=/home/jhenson3/runs/fix_keys_%j.out
#SBATCH --error=/home/jhenson3/runs/fix_keys_%j.err
#SBATCH --time=4:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=2

source /home/jhenson3/RAModel/.venv/bin/activate

python /home/jhenson3/preprocessing/fix_key_signatures.py \
    --datasets_dir /scratch/jhenson3/datasets/processed_jsonl_files
