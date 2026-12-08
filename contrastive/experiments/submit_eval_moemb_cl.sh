#!/bin/bash
#SBATCH --job-name=eval_moemb_cl
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs_moemb/slurm_eval_moemb_cl_%j.log
#
# Mentor priority #2 ("fine-tune MoEmb with our CL pipeline"), evaluation
# half: discovery + retrieval for the contrastively fine-tuned MoEmb backbone
# (job 31462935, runs_moemb/40songs_cl/backbone_finetuned.ckpt -- 25 epochs,
# zero errors), run the SAME way as the existing frozen-MoEmb baseline
# (results/discovery/moemb, results/retrieval/moemb) so the two are directly
# comparable: same 26 qualifying pieces, same Otsu+average-linkage discovery
# method, same shared-budget retrieval metrics.
#
# Our fine-tuning only ever updates model.backbone (bare MidiModernBERT);
# MoEmb's real 64-d embedding head stays whatever contrast_0.ckpt shipped
# with, loaded first and then had its backbone weights swapped -- see the
# finetuned_backbone branch added to baseline_moemb.py's load_stage() and
# compare_pattern_retrieval_baselines.py's load_moemb() this session.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle
export MOEMB_FINETUNED_BACKBONE=/home/jhenson3/contrastive/runs_moemb/40songs_cl/backbone_finetuned.ckpt
export MOEMB_OUT_DIR="$EVAL_ROOT/code/results/discovery/moemb_cl"
export MOEMB_LABEL=moemb_cl
export MOEMB_TMP_DIR=/scratch/jhenson3/moemb_cl_csv_tmp
# Must match whatever the existing frozen-baseline discovery result
# (results/discovery/moemb, n=26) was run with -- its default (0) only scores
# 19/26 pieces (anything over MAX_LEN=1024 notes is skipped outright), but
# that frozen result has n=26, so it was run with ALL_PIECES=1. Without this,
# the fine-tuned run silently scores a different, easier 19-piece subset and
# the two numbers aren't comparable.
export MOEMB_ALL_PIECES=1

mkdir -p "$MOEMB_OUT_DIR" "$MOEMB_TMP_DIR"

cd "$EVAL_ROOT/code"

echo "=== discovery: moemb_cl ==="
python baseline_moemb.py 2>&1 | grep -v "mxl timing"

echo
echo "=== retrieval: moemb_cl ==="
python compare_pattern_retrieval_baselines.py --encoder moemb \
    --pieces qualifying26 \
    --moemb-tmp-dir "$MOEMB_TMP_DIR" \
    --output_dir "results/retrieval/moemb_cl"

echo
echo "ALL DONE -- discovery in $MOEMB_OUT_DIR, retrieval in $EVAL_ROOT/code/results/retrieval/moemb_cl"
