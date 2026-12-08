#!/bin/bash
#SBATCH --job-name=eval_bps_bl
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_eval_bps_bl_%j.log
#
# BPS discovery+retrieval using the baseline architectures (M2BERT, MoEmb),
# same adapted pipeline (our own discovery algorithm on top of their
# embeddings) already used for the 26-piece URPattern comparison.
#
# IMPORTANT fold-leakage scoping (confirmed from MoEmb's own
# extract_csv_embedding.py folds_lookup): contrast_0.ckpt/boundary_0.ckpt/
# mnid_0.ckpt were trained on BPS pieces 8-32 and only held out 1-7 as their
# test fold. We only have the fold-0 checkpoints on the cluster (no _1.._4),
# so MoEmb is restricted here to BPS-01..BPS-07 ONLY -- running it on 8-32
# would be scoring pieces the model already memorized during training.
# M2BERT has no such concern (not supervised on BPS at all), so it runs on
# the full 32-piece set.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle

cd "$EVAL_ROOT/code"

BPS_ALL32=$(python3 -c "print(','.join(f'BPS-{i:02d}' for i in range(1,33)))")
BPS_FOLD0=$(python3 -c "print(','.join(f'BPS-{i:02d}' for i in range(1,8)))")

echo "=== M2BERT frozen, discovery (BPS, 32 pieces) ==="
# baseline_m2bert.py's own URP variable reads URPATTERN_BASE independently of
# urpattern_eval.py's (EVAL_ROOT-derived) one and has a different, wrong-for-
# this-bundle default -- needed for its direct .mid file reads.
export URPATTERN_BASE="$EVAL_ROOT/dataset/URPattern-Dataset/Annotated"
export M2B_CKPT=/scratch/jhenson3/baselines/m2bert_ckpt/model_best.ckpt
export M2B_OUT_DIR="$EVAL_ROOT/code/results/discovery_bps/m2bert_frozen"
export M2B_LABEL=m2bert_frozen
mkdir -p "$M2B_OUT_DIR"
python baseline_m2bert.py $(python3 -c "print(' '.join(f'BPS-{i:02d}' for i in range(1,33)))")

echo
echo "=== M2BERT frozen, retrieval (BPS, 32 pieces) ==="
python compare_pattern_retrieval_baselines.py --encoder m2bert \
    --pieces "$BPS_ALL32" \
    --output_dir results/retrieval/bps_m2bert_frozen

echo
echo "=== MoEmb frozen, discovery (BPS, fold-0 held-out 7 pieces ONLY) ==="
export MOEMB_OUT_DIR="$EVAL_ROOT/code/results/discovery_bps_fold0/moemb"
export MOEMB_LABEL=moemb
export MOEMB_TMP_DIR=/scratch/jhenson3/moemb_bps_csv_tmp
export MOEMB_ALL_PIECES=1
mkdir -p "$MOEMB_OUT_DIR" "$MOEMB_TMP_DIR"
python baseline_moemb.py $(python3 -c "print(' '.join(f'BPS-{i:02d}' for i in range(1,8)))")

echo
echo "=== MoEmb frozen, retrieval (BPS, fold-0 held-out 7 pieces ONLY) ==="
python compare_pattern_retrieval_baselines.py --encoder moemb \
    --pieces "$BPS_FOLD0" \
    --moemb-tmp-dir "$MOEMB_TMP_DIR" \
    --output_dir results/retrieval/bps_moemb_fold0

# MoEmb after CL (our own fine-tuned backbone) -- same fold-0 restriction, but
# unlike M2BERT-after-CL this checkpoint IS on the cluster (we trained it
# here, not on the laptop), so no gap to flag.
echo
echo "=== MoEmb after CL, discovery (BPS, fold-0 held-out 7 pieces ONLY) ==="
export MOEMB_FINETUNED_BACKBONE=/home/jhenson3/contrastive/runs_moemb/40songs_cl/backbone_finetuned.ckpt
export MOEMB_OUT_DIR="$EVAL_ROOT/code/results/discovery_bps_fold0/moemb_cl"
export MOEMB_LABEL=moemb_cl
mkdir -p "$MOEMB_OUT_DIR"
python baseline_moemb.py $(python3 -c "print(' '.join(f'BPS-{i:02d}' for i in range(1,8)))")

echo
echo "=== MoEmb after CL, retrieval (BPS, fold-0 held-out 7 pieces ONLY) ==="
python compare_pattern_retrieval_baselines.py --encoder moemb \
    --pieces "$BPS_FOLD0" \
    --moemb-tmp-dir "$MOEMB_TMP_DIR" \
    --output_dir results/retrieval/bps_moemb_cl_fold0

echo
echo "ALL DONE"
echo "  M2BERT frozen (32 pieces): results/discovery_bps/m2bert_frozen, results/retrieval/bps_m2bert_frozen"
echo "  M2BERT after CL: SKIPPED -- checkpoint only exists on the laptop, not uploaded to the cluster"
echo "  MoEmb frozen (fold-0, 7 pieces only -- no leakage): results/discovery_bps_fold0/moemb, results/retrieval/bps_moemb_fold0"
echo "  MoEmb after CL (fold-0, 7 pieces only): results/discovery_bps_fold0/moemb_cl, results/retrieval/bps_moemb_cl_fold0"
