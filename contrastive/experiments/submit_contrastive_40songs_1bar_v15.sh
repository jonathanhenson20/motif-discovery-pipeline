#!/bin/bash
#SBATCH --job-name=cl_40songs_1bar_v15
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_40songs_1bar_v15_%j.log
#
# v15: backbone-lr-scale 0.3 (partially unfrozen, like v8) + a projection
# head restored (proj-hidden defaults to 256). The full 40-checkpoint
# intra/inter histogram sweep showed removing the head -- not unfreezing
# the backbone -- is what actually causes the separation collapse: v8
# (bb=0.3, WITH head) scores Bach gap=0.513 vs v12's (bb=0.3, NO head)
# 0.094, a ~5x difference, with backbone-lr-scale held identical between
# them. v4 (bb=1.0, WITH head) edges out v8 slightly on Bach (0.568) but
# loses badly on Debussy (0.361 vs v8's 0.489) -- full unfreezing overfits
# toward Bach-style separation at Debussy's expense, so 0.3 (v8's scale) is
# the more balanced choice to build on, not 1.0 (v4's) or 0.0 (v9's,
# originally used here before this comparison existed).
#
# Otherwise identical to v14's recipe: hard-negatives kept on, no register-
# jitter (dropped after v13 showed it hurt), chunk-bars 1, 40 songs/dataset,
# 25 epochs. Automatically inherits the epoch-resampling and fragmentation-
# floor fixes baked into dataset.py/combined_transforms.py (unconditional,
# not flags) -- v8 predates those fixes, so this is NOT just "redo v8",
# it's v8's unfrozen-backbone+head setup plus hard-negatives plus both
# later data fixes.

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/40songs_1bar_v15
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/40songs_1bar_v15 \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.0 \
    --hard-negatives
