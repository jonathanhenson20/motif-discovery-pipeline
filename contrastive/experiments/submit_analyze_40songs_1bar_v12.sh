#!/bin/bash
#SBATCH --job-name=analyze_40songs_1bar_v12
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_analyze_40songs_1bar_v12_%j.log

module load gcc
source ~/RAModel/.venv/bin/activate
python ~/analysis_out/scripts/reporting/analyze_transforms.py \
    --jsonl /scratch/jhenson3/datasets/processed_jsonl_files/pop909_official_train_processed.jsonl \
    --chunk-bars 1 \
    --ckpt ~/contrastive/runs/40songs_1bar_v12/backbone_finetuned.ckpt \
    --out-dir ~/contrastive/runs/40songs_1bar_v12/analysis
