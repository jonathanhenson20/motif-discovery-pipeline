#!/bin/bash
#SBATCH --job-name=cl_v24_t4
#SBATCH --partition=preempt
#SBATCH --gres=gpu:T4:1
#SBATCH --requeue
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=20:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_v24_t4_%j.log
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

OUT=~/contrastive/runs/40songs_1bar_v24_tismir_t4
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

# ── why this variant ──────────────────────────────────────────────────────────
# The gpu partition's only usable cards are the 3 A100 nodes (bhg0052/0054/0056),
# all held by 5-day jobs. Everything else there is K80/K20 -- Kepler, sm_35/sm_37,
# for which torch 2.5.1+cu124 ships no compiled kernels at all, so they would
# fail at the first CUDA call no matter how long you wait.
#
# preempt/bhg0048 has T4s (Turing, sm_75), which this PyTorch does support.
# Trade-offs vs the A100 version:
#   - roughly 4-5x slower, hence 20h instead of 12h
#   - 16GB VRAM instead of 40GB; if batch 128 OOMs, drop to 64
#   - PREEMPTIBLE: the node's owner can evict this job. --requeue lets slurm
#     resubmit it, and ModelCheckpoint writes top-3 by val/loss every epoch to
#     $OUT/checkpoints, so at most one epoch is lost. NOTE the final
#     backbone_finetuned.ckpt is only written after fit() completes -- a
#     preempted run leaves lightning checkpoints that need converting by hand.
#
# Race both: submit this AND the A100 version, cancel whichever loses.
