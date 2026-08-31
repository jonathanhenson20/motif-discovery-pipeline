#!/bin/bash
#SBATCH --job-name=cl_v25_note
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
# v19 logs show 26s/epoch x 25 epochs = ~11 min of training. 12h was ~30x
# oversized and made the job ineligible for backfill between the 5-day A100
# jobs; 1h is still ~4x headroom for dataset construction + checkpointing.
#SBATCH --time=08:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_v25_noteloss_%j.log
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
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16

OUT=~/contrastive/runs/40songs_1bar_v25_noteloss_cpu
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
    --pool attention \
    --note-loss-weight 1.0

# ── v25: STAGE B ───────────────────────────────────────────────────────────────────
# Identical to v24 (the control, same backbone/recipe) PLUS the note-level
# correspondence InfoNCE at weight 1.0: for anchor note k the positive is its
# KNOWN image under the drawn transform (identity map for the 10 count-
# preserving order-preserving transforms, reversed for full retrograde 'r',
# skipped for count-changing ra_an/pa_ra_an and raw-pat fallbacks).
#
# Motivation: extent is the measured bottleneck (Occ-F), and the one place
# fine-tuning has ever helped is diagonal tracing on the note-level similarity
# matrix (v19 0.263 vs pretrain 0.212) -- this loss sharpens exactly those
# diagonals, using alignment labels the transform pipeline provides for free.
# Compare v25 vs v24 vs tismir-pretrain at 5-note windows AND with
# diagonal_extract.py, where the note-level objective should matter most.
#
# ── why CPU ───────────────────────────────────────────────────────────────────
# All three A100 nodes run 5-day jobs AND are already reserved by other users
# (sparaman -> bhg0052/0054, kgangara -> bhg0056) for the moment they free up on
# Aug 25. Backfill cannot help: it needs an IDLE-but-reserved node to slip a
# short job into, and these are actively running. Shortening walltime therefore
# does nothing here.
#
# This model is small (hidden=128, 5 GNN layers) and v19 logs show 26s/epoch on
# an A100 for 129 batches -- ~11 min of training for 25 epochs. CPU should be
# perhaps 5-10x slower, so 1-2 hours, and the standard partition has been
# starting jobs within a minute. 8h limit is generous headroom.
#
# train_contrastive.py uses pytorch-lightning's accelerator default, which falls
# back to CPU when no GPU is visible -- no code change needed.
