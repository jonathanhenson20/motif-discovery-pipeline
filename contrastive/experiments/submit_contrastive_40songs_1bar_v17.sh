#!/bin/bash
#SBATCH --job-name=cl_40songs_1bar_v17
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_40songs_1bar_v17_%j.log
#
# v17: v16's recipe (bb=0.3, head, hard-negatives, 12 transforms -- di_pa,
# ci_pa, fr_seq, fr_single, rt_ra, pr, ci excluded) AS ACTUALLY RUN, on the
# new dpitch-fixed pretrain backbone instead of the old one.
#
# Why "as actually run": v15/v16's submit scripts' comments and their real
# --backbone-lr-scale flags disagree with each other (v15's comment argues
# for 0.3 but the script passed 0.0; v16's comment says "identical to v15"
# but passed 0.3). This reproduces v16's flags exactly as they executed,
# not what either comment claims.
#
# New backbone: ~/runs/graph_edge_pretrain_dpitch_fixed/epoch27-step73927-
# val_loss2.5640.ckpt (tag dir-bertmask-dt48-top20-dpitch-fixed), picked
# over its sibling epoch31 checkpoint for lower val_loss. Adds a real
# dpitch edge feature (pitch[dst]-pitch[src], clipped +-12 semitones) that
# the old "dpitch" checkpoint's name implied but never actually computed --
# see the checkpoint-provenance memory. build_candidates/pattern_graph.py
# were patched (cherry-picked from RAModel's ismir2026 branch, not by
# switching branches -- that branch separately breaks Piece.from_dict) to
# populate it. Verified via a CPU-only smoke test that the new backbone
# loads with missing=0/unexpected=0 and that dpitch measurably changes the
# backbone's output (not a dead adapter).
#
# v1-v16's full_finetuned.ckpt files are NOT --init-ckpt compatible with
# this backbone (different edge_fuse input size), so this trains from the
# pretrained backbone + a fresh projection head, same as every prior run.

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/40songs_1bar_v17
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/40songs_1bar_v17 \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.3 \
    --hard-negatives \
    --exclude-transforms di_pa ci_pa fr_seq fr_single rt_ra pr ci
