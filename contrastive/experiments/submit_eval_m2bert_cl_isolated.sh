#!/bin/bash
#SBATCH --job-name=eval_m2bert_cl_iso
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_eval_m2bert_cl_iso_%j.log
#
# Fills the missing "M2BERT after CL" single-pattern (isolated) row in the
# user's all_results_summary.csv (26-piece URPattern set) -- the shared-
# budget m2bert_cl result already exists, isolated never ran for this
# checkpoint. Mirrors m2bert_frozen_isolated's exact invocation
# (--encoder m2bert --isolated, default qualifying26 pieces), just adding
# --checkpoint to point at our fine-tuned backbone instead of the frozen
# default.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle

cd "$EVAL_ROOT/code"

python compare_pattern_retrieval_baselines.py --encoder m2bert \
    --checkpoint /home/jhenson3/contrastive/runs_m2bert/backbone_finetuned.ckpt \
    --isolated \
    --output_dir results/retrieval/m2bert_cl_isolated
