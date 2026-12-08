#!/bin/bash
#SBATCH --job-name=diag_v28_p90
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_diag_v28_pctl90_%j.log
#
# Redo of diag_v28 (job 31436663) with the percentile grid that actually
# matters: the default DIAG_PCTLS (97,99,99.5) doesn't include pctl90, the
# threshold the original Stage B study found was best (v25 Occ=0.250,
# tismir=0.140 there, vs this run's ~0.05 ceiling on the wrong part of the
# curve). Includes 90 plus neighbors to see the actual peak, not just confirm
# it's missing.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle
export DIAG_CKPTS=tismir,v25,v28
export DIAG_PCTLS=85,90,93,95,97
export DIAG_OUT_DIR="$EVAL_ROOT/code/results/diagonal_v28_pctl90"

cd "$EVAL_ROOT"
mkdir -p "$DIAG_OUT_DIR"
python code/diagonal_extract.py
