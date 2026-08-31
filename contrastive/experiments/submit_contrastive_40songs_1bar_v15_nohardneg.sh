#!/bin/bash
#SBATCH --job-name=cl_40songs_1bar_v15_nohardneg
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_40songs_1bar_v15_nohardneg_%j.log
#
# Same as submit_contrastive_40songs_1bar_v15.sh (backbone-lr-scale 0.3,
# like v8, + projection head restored -- see that script for the v8-vs-v12
# evidence) but without --hard-negatives. Isolates whether hard-negative
# sampling itself is helping or hurting on top of the head-restored,
# partially-unfrozen setup (separate question from the v12-era
# hard-negatives ablation, which was always confounded with no-proj-head).

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/40songs_1bar_v15_nohardneg
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/40songs_1bar_v15_nohardneg \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.3
