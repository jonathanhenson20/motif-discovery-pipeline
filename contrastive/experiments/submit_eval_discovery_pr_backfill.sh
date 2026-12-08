#!/bin/bash
#SBATCH --job-name=disc_pr
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_disc_pr_%j.log
#
# 2026-11-03: backfill Precision/Recall for every discovery metric (Est/Occ/
# 3L currently only have F1 in all_results_summary.csv and bps_round1_
# results.csv, same as retrieval's Hard/Exact/Note/Onset already have).
# mir_eval.pattern's establishment_FPR/occurrence_FPR/three_layer_FPR always
# returned (F, P, R) -- discover_ours.py/baseline_m2bert.py/baseline_moemb.py
# just discarded indices [1]/[2] (score() in encoding_context_compare.py and
# each baseline's own local copy). Extended all three score() functions to
# return (F,F,F, P,P,R... ) -- see each file's own comment -- so this is a
# straight RERUN of discovery (no algorithm change), writing P/R into each
# summary.json/baseline_*.json alongside the existing F1 fields. Every F1
# below should reproduce the existing CSV values exactly (sanity check).
#
# Covers exactly the methods in all_results_summary.csv (26-piece) and
# bps_round1_results.csv (BPS): PatternGraph tismir/v25/v28/weighted_padcrop
# (+relevant_padcrop for BPS only), M2BERT frozen/after-CL, MoEmb frozen/
# after-CL (BPS: fold-0 7 pieces only, no leakage -- see submit_eval_bps_
# baselines.sh's own comment).

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle

cd "$EVAL_ROOT/code"

BPS_ALL32_SPACE=$(python3 -c "print(' '.join(f'BPS-{i:02d}' for i in range(1,33)))")
BPS_FOLD0_SPACE=$(python3 -c "print(' '.join(f'BPS-{i:02d}' for i in range(1,8)))")

# ============================================================ 26-piece (URPattern)
echo "=== PatternGraph tismir/v25/v28/weighted_padcrop, discovery, 26-piece ==="
export DISC_OUT_DIR=results/discovery
ENC_CKPTS=tismir,v25,v28,weighted_padcrop python discover_ours.py

echo
echo "=== M2BERT frozen, discovery, 26-piece ==="
export URPATTERN_BASE="$EVAL_ROOT/dataset/URPattern-Dataset/Annotated"
unset M2B_CKPT M2B_NOTES
export M2B_OUT_DIR="$EVAL_ROOT/code/results/discovery/m2bert_frozen"
export M2B_LABEL=m2bert_frozen
mkdir -p "$M2B_OUT_DIR"
python baseline_m2bert.py

echo
echo "=== M2BERT after CL, discovery, 26-piece ==="
export M2B_CKPT=/home/jhenson3/contrastive/runs_m2bert/backbone_finetuned.ckpt
export M2B_OUT_DIR="$EVAL_ROOT/code/results/discovery/m2bert_cl"
export M2B_LABEL=m2bert_cl
mkdir -p "$M2B_OUT_DIR"
python baseline_m2bert.py
unset M2B_CKPT

echo
echo "=== MoEmb frozen, discovery, 26-piece ==="
unset MOEMB_FINETUNED_BACKBONE
export MOEMB_OUT_DIR="$EVAL_ROOT/code/results/discovery/moemb"
export MOEMB_LABEL=moemb
export MOEMB_TMP_DIR=/scratch/jhenson3/moemb_csv_tmp
export MOEMB_ALL_PIECES=1
mkdir -p "$MOEMB_OUT_DIR" "$MOEMB_TMP_DIR"
python baseline_moemb.py

echo
echo "=== MoEmb after CL, discovery, 26-piece ==="
export MOEMB_FINETUNED_BACKBONE=/home/jhenson3/contrastive/runs_moemb/40songs_cl/backbone_finetuned.ckpt
export MOEMB_OUT_DIR="$EVAL_ROOT/code/results/discovery/moemb_cl"
export MOEMB_LABEL=moemb_cl
mkdir -p "$MOEMB_OUT_DIR"
python baseline_moemb.py
unset MOEMB_FINETUNED_BACKBONE

# ============================================================ BPS (32-piece)
echo
echo "=== PatternGraph tismir/v25/v28/relevant_padcrop/weighted_padcrop, discovery, BPS ==="
export DISC_OUT_DIR=results/discovery_bps
ENC_CKPTS=tismir,v25,v28,relevant_padcrop,weighted_padcrop python discover_ours.py $BPS_ALL32_SPACE

echo
echo "=== M2BERT frozen, discovery, BPS (5-note windows) ==="
unset M2B_CKPT
export M2B_NOTES=5
export M2B_OUT_DIR="$EVAL_ROOT/code/results/discovery_bps_5note/m2bert_frozen"
export M2B_LABEL=m2bert_frozen_5note
mkdir -p "$M2B_OUT_DIR"
python baseline_m2bert.py $BPS_ALL32_SPACE

echo
echo "=== M2BERT after CL, discovery, BPS (5-note windows) ==="
export M2B_CKPT=/home/jhenson3/contrastive/runs_m2bert/backbone_finetuned.ckpt
export M2B_OUT_DIR="$EVAL_ROOT/code/results/discovery_bps_5note/m2bert_cl"
export M2B_LABEL=m2bert_cl_5note
mkdir -p "$M2B_OUT_DIR"
python baseline_m2bert.py $BPS_ALL32_SPACE
unset M2B_CKPT M2B_NOTES

echo
echo "=== MoEmb frozen, discovery, BPS (fold-0 held-out 7 pieces ONLY) ==="
unset MOEMB_FINETUNED_BACKBONE
export MOEMB_OUT_DIR="$EVAL_ROOT/code/results/discovery_bps_fold0/moemb"
export MOEMB_LABEL=moemb
export MOEMB_TMP_DIR=/scratch/jhenson3/moemb_bps_csv_tmp
export MOEMB_ALL_PIECES=1
mkdir -p "$MOEMB_OUT_DIR" "$MOEMB_TMP_DIR"
python baseline_moemb.py $BPS_FOLD0_SPACE

echo
echo "=== MoEmb after CL, discovery, BPS (fold-0 held-out 7 pieces ONLY) ==="
export MOEMB_FINETUNED_BACKBONE=/home/jhenson3/contrastive/runs_moemb/40songs_cl/backbone_finetuned.ckpt
export MOEMB_OUT_DIR="$EVAL_ROOT/code/results/discovery_bps_fold0/moemb_cl"
export MOEMB_LABEL=moemb_cl
mkdir -p "$MOEMB_OUT_DIR"
python baseline_moemb.py $BPS_FOLD0_SPACE

echo
echo "ALL DONE"
