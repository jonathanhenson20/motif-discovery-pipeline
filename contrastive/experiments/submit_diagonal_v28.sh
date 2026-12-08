#!/bin/bash
#SBATCH --job-name=diag_v28
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_diag_v28_%j.log
#
# Diagonal tracing is the one eval where fine-tuning has shown real,
# reproducible signal before (v25 > v24 > tismir at every tested threshold).
# Checks whether v28 (variable time-window training) follows the same
# pattern, or whether this axis specifically fails to help even there.
# v28 already registered in diagonal_extract.py's _KNOWN dict this session.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle
export DIAG_CKPTS=tismir,v25,v28
export DIAG_OUT_DIR="$EVAL_ROOT/code/results/diagonal_v28"

cd "$EVAL_ROOT"
mkdir -p "$DIAG_OUT_DIR"
python code/diagonal_extract.py
