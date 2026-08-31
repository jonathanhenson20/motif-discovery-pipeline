#!/bin/bash
#SBATCH --job-name=cl_20songs_1bar_dpitch_v2
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_20songs_1bar_dpitch_v2_%j.log
#
# Same config as submit_contrastive_20_1bar_dpitch.sh, rerun after fixing
# dataset.py's TRANSFORMS to actually include pa_tt/di (key_sig was being
# extracted then discarded before reaching the transform sampler -- those two
# transforms were never used as a training signal at all). v2 = same
# hyperparams, fixed transform set.

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/20songs_1bar_dpitch_v2
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/20songs_1bar_dpitch_v2 \
    --epochs 10 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 20 \
    --chunk-bars 1
