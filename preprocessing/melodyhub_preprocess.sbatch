#!/bin/bash
#SBATCH --job-name=melodyhub_preprocess
#SBATCH --partition=standard
#SBATCH --output=/home/jhenson3/runs/melodyhub_%j.out
#SBATCH --error=/home/jhenson3/runs/melodyhub_%j.err
#SBATCH --time=24:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4

source /home/jhenson3/RAModel/.venv/bin/activate

python /home/jhenson3/preprocessing/preprocess_melodyhub.py \
    --dataset_dir /home/jhenson3/datasets/MelodyHub \
    --output_dir  /home/jhenson3/datasets/melodyhub_processed