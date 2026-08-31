#!/bin/bash
#SBATCH --job-name=cl_40songs_2bar_v12
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_40songs_2bar_v12_%j.log
#
# Same recipe as submit_contrastive_40songs_1bar_v12.sh (v8-based
# backbone-lr-scale 0.3, no projection head, hard negatives, POP909
# key-signature + 1/4-as-4/4 fixes, fair transform-selection exposure via
# dataset.py's running-deficit priority) but at --chunk-bars 2 -- larger
# windows give the fragmentation transforms (fr_seq/fr_single/fr_truncate)
# more notes to work with, since their note floor is a fraction of the
# window's own note count and 1-bar windows are often too sparse to clear it
# (see dataset.py's fragmentation comment: "mostly a no-op on 1-bar windows,
# meaningful on 2/4-bar parents").

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/40songs_2bar_v12
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/40songs_2bar_v12 \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 2 \
    --backbone-lr-scale 0.3 \
    --no-proj-head \
    --hard-negatives
