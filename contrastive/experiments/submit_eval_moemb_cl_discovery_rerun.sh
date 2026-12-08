#!/bin/bash
#SBATCH --job-name=eval_moemb_disc2
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs_moemb/slurm_eval_moemb_disc2_%j.log
#
# Rerun of moemb_cl's discovery half only (job 31463131 scored just 19/26
# pieces -- missing MOEMB_ALL_PIECES=1, which the existing frozen-baseline
# result at results/discovery/moemb (n=26) must have been run with). The
# retrieval half of 31463131 already processed all 26 pieces correctly
# (compare_pattern_retrieval_baselines.py's encoder always flattens every
# chunk, no MAX_LEN-skip path exists there) so it does not need rerunning.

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
export MOEMB_ALL_PIECES=1

mkdir -p "$MOEMB_OUT_DIR" "$MOEMB_TMP_DIR"

cd "$EVAL_ROOT/code"

echo "=== discovery: moemb_cl (rerun, ALL_PIECES=1) ==="
python baseline_moemb.py 2>&1 | grep -v "mxl timing"

echo
echo "ALL DONE -- discovery in $MOEMB_OUT_DIR"
