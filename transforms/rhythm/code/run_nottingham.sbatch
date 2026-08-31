#!/bin/bash
#SBATCH --job-name=nottingham_preprocess
#SBATCH --partition=standard
#SBATCH --output=/home/clabian2/runs/nottingham%j.out
#SBATCH --error=/home/clabian2/runs/nottingham%j.err
#SBATCH --time=24:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4

source /software/miniforge3/25.3.0-3/etc/profile.d/conda.sh
conda activate /scratch/clabian2/conda-envs/ramodel
source /scratch/clabian2/RAModel/.venv/bin/activate
cd /scratch/clabian2/URPattern-Dataset/code
python build_dataset.py --source nottingham
