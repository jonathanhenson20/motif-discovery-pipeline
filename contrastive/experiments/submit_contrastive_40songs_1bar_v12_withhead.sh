#!/bin/bash
#SBATCH --job-name=cl_40songs_1bar_v12_withhead
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_40songs_1bar_v12_withhead_%j.log
#
# Ablation isolating ONE of v12's two simultaneous changes vs v9/v11
# (backbone-lr-scale 0.0->0.3 AND no-proj-head at the same time). The
# intra/inter motif-similarity histogram (urpattern_intra_inter_histogram.py)
# showed pretrained/v9/all three v11 variants (all backbone-lr-scale=0.0,
# i.e. frozen backbone) preserve separation closely, while v12 onward
# (backbone-lr-scale=0.3 + no-proj-head, always together, never separated)
# all show a sharp, consistent drop on both Bach and Debussy -- so it's not
# known whether unfreezing the backbone, removing the head, or their
# combination is responsible.
#
# The reverse ablation (frozen backbone + no head) is NOT a valid
# alternative -- train_contrastive.py itself rejects
# --no-proj-head with --backbone-lr-scale 0.0 ("leaves nothing to train"),
# since with the backbone frozen and no head, there is no trainable
# parameter left for the InfoNCE loss to act on at all. So this is the one
# meaningful new data point: same as v12 (backbone-lr-scale 0.3,
# hard-negatives, all else identical) but WITH a projection head restored
# (proj-hidden defaults to 256, matching v9's head size) -- isolates
# "does unfreezing the backbone alone, still buffered by a disposable head,
# already cause the separation collapse, or does it only happen once the
# head is ALSO removed and the loss lands directly on the backbone."

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/40songs_1bar_v12_withhead
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/40songs_1bar_v12_withhead \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.3 \
    --hard-negatives
