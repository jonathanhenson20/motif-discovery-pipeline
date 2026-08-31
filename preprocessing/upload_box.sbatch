#!/bin/bash
#SBATCH --job-name=box_upload
#SBATCH --partition=standard
#SBATCH --output=/home/jhenson3/runs/box_upload_%j.out
#SBATCH --error=/home/jhenson3/runs/box_upload_%j.err
#SBATCH --time=12:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2

/home/jhenson3/.local/bin/rclone copy /scratch/jhenson3/datasets/MelodyHub/train.jsonl box:MIDIDatasets/MelodyHub --progress

/home/jhenson3/.local/bin/rclone copy /scratch/jhenson3/datasets/processed_jsonl_files/ box:Processed_Datasets --progress
