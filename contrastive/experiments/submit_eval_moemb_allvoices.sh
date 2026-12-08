#!/bin/bash
#SBATCH --job-name=eval_moe_av
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs_moemb/slurm_eval_moe_av_%j.log
#
# Eval for moemb_allvoices (see submit_contrastive_moemb_allvoices.sh).
# Discovery (26-piece + BPS) + retrieval (shared-budget and isolated, both
# datasets). MOEMB_ALL_PIECES=1 matches submit_eval_moemb_cl.sh's own
# requirement (default 0 skips anything over MAX_LEN=1024 notes, scoring a
# different/easier subset -- not comparable otherwise).

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle

cd "$EVAL_ROOT/code"

CKPT=/home/jhenson3/contrastive/runs_moemb_allvoices/backbone_finetuned.ckpt
BPS_ALL32=$(python3 -c "print(','.join(f'BPS-{i:02d}' for i in range(1,33)))")
BPS_ALL32_SPACE=$(python3 -c "print(' '.join(f'BPS-{i:02d}' for i in range(1,33)))")

export MOEMB_FINETUNED_BACKBONE="$CKPT"
export MOEMB_ALL_PIECES=1

echo "=== discovery, 26-piece ==="
export MOEMB_OUT_DIR="$EVAL_ROOT/code/results/discovery/moemb_allvoices"
export MOEMB_LABEL=moemb_allvoices
export MOEMB_TMP_DIR=/scratch/jhenson3/moemb_allvoices_csv_tmp
mkdir -p "$MOEMB_OUT_DIR" "$MOEMB_TMP_DIR"
python baseline_moemb.py 2>&1 | grep -v "mxl timing"

echo
echo "=== discovery, BPS ==="
export MOEMB_OUT_DIR="$EVAL_ROOT/code/results/discovery_bps/moemb_allvoices"
mkdir -p "$MOEMB_OUT_DIR"
python baseline_moemb.py $BPS_ALL32_SPACE 2>&1 | grep -v "mxl timing"

echo
echo "=== retrieval, shared-budget, 26-piece ==="
python compare_pattern_retrieval_baselines.py --encoder moemb \
    --moemb-tmp-dir "$MOEMB_TMP_DIR" \
    --output_dir results/retrieval/moemb_allvoices

echo
echo "=== retrieval, isolated, 26-piece ==="
python compare_pattern_retrieval_baselines.py --encoder moemb \
    --moemb-tmp-dir "$MOEMB_TMP_DIR" --isolated \
    --output_dir results/retrieval/moemb_allvoices_isolated

echo
echo "=== retrieval, shared-budget, BPS ==="
python compare_pattern_retrieval_baselines.py --encoder moemb \
    --moemb-tmp-dir "$MOEMB_TMP_DIR" --pieces "$BPS_ALL32" \
    --output_dir results/retrieval/bps_moemb_allvoices

echo
echo "=== retrieval, isolated, BPS ==="
python compare_pattern_retrieval_baselines.py --encoder moemb \
    --moemb-tmp-dir "$MOEMB_TMP_DIR" --pieces "$BPS_ALL32" --isolated \
    --output_dir results/retrieval/bps_moemb_allvoices_isolated

echo
echo "ALL DONE"
