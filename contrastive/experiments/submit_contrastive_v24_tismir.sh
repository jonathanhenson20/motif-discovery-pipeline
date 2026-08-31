#!/bin/bash
#SBATCH --job-name=cl_v24_tismir
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A100:1
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
# v19 logs show 26s/epoch x 25 epochs = ~11 min of training. 12h was ~30x
# oversized and made the job ineligible for backfill between the 5-day A100
# jobs; 1h is still ~4x headroom for dataset construction + checkpointing.
#SBATCH --time=01:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_v24_tismir_%j.log
#
# v24: the v19 recipe (attention pooling, bb=0.3, hard negatives, 14 transforms)
# re-run on the NEW TISMIR backbone instead of the dpitch-fixed one.
#   backbone: /scratch/jhenson3/runs/4bar-2beat-rhythm-pitch-top20/
#             epoch37-step357826-val_loss3.4517.ckpt
#
# REQUIRES RAModel on the ismir2026 branch, plus two files restored from the
# stash that the branch switch removed:
#   git checkout stash@{0}   -- ramodel/loss/info_nce.py        (info_nce_masked)
#   git checkout stash@{0}^3 -- ramodel/module/barlow_twins.py  (was untracked)
#
# v1-v23 checkpoints are NOT --init-ckpt compatible: this backbone fuses four
# edge fields (dbar/dpos/dpitch/same_part) where the old one fused six
# (+is_vertical, +drum_pair), so edge_fuse's input dimension differs. Train from
# the pretrained backbone plus a fresh projection head, as every prior run did.
#
# GPU NOTE: all three A100 nodes are routinely held by 5-day jobs -- the last
# gpu-partition submission estimated a start ~1.5 days out. The 18 idle GPU
# nodes are K80/K20 with CUDA 11.0 drivers this PyTorch cannot use, so asking
# for "any GPU" would land on an incompatible node. Check `squeue --start`; if
# the wait is long, this is a training job and genuinely does need the A100
# (unlike the eval jobs, which run fine on `standard` in minutes).

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate

OUT=~/contrastive/runs/40songs_1bar_v24_tismir
mkdir -p "$OUT"

python ~/contrastive/train_contrastive.py \
    --out-dir "$OUT" \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.3 \
    --hard-negatives \
    --exclude-transforms di_pa ci_pa fr_seq fr_single rt_ra pr ci \
    --pool attention
