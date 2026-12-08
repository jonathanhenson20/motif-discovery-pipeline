#!/bin/bash
#SBATCH --job-name=eval_bl_iso
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_eval_bl_iso_%j.log
#
# "Single pattern retrieval" (--isolated) for the baseline encoders --
# previously only ever run for PatternGraph checkpoints. summarize_isolated_
# results.py's M2BERT/MoEmb rows were silently pointing at the SHARED-budget
# retrieval_metrics.json (no isolated run ever existed), so those numbers
# were duplicates, not real isolated results. compare_pattern_retrieval_
# baselines.py now has the same --isolated flag as evaluate_pattern_
# retrieval.py (ported this session).
#
# Covers 3 of the 4 cells: M2BERT frozen, MoEmb frozen, MoEmb after CL.
# M2BERT-after-CL is MISSING here -- its fine-tuned checkpoint
# (backbone_finetuned.ckpt) only exists on the laptop
# (C:\Users\Jonat\contrastive\runs_m2bert\, per the existing non-isolated
# m2bert_cl retrieval_metrics.json's recorded checkpoint path) and was never
# uploaded to the cluster. Upload it to e.g.
# /home/jhenson3/contrastive/runs_m2bert/backbone_finetuned.ckpt and re-run
# with --checkpoint pointed at it to fill in that 4th cell.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle

cd "$EVAL_ROOT/code"

echo "=== M2BERT frozen, isolated ==="
python compare_pattern_retrieval_baselines.py --encoder m2bert \
    --pieces qualifying26 --isolated \
    --output_dir results/retrieval/m2bert_frozen_isolated

echo
echo "=== MoEmb frozen, isolated ==="
python compare_pattern_retrieval_baselines.py --encoder moemb \
    --pieces qualifying26 --isolated \
    --moemb-tmp-dir /scratch/jhenson3/moemb_frozen_iso_csv_tmp \
    --output_dir results/retrieval/moemb_isolated

echo
echo "=== MoEmb after CL, isolated ==="
export MOEMB_FINETUNED_BACKBONE=/home/jhenson3/contrastive/runs_moemb/40songs_cl/backbone_finetuned.ckpt
python compare_pattern_retrieval_baselines.py --encoder moemb \
    --pieces qualifying26 --isolated \
    --moemb-tmp-dir /scratch/jhenson3/moemb_cl_iso_csv_tmp \
    --output_dir results/retrieval/moemb_cl_isolated

echo
echo "ALL DONE -- M2BERT-after-CL isolated still needs its checkpoint uploaded to the cluster."
