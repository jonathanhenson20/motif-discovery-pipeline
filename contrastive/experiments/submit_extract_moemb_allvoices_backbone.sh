#!/bin/bash
#SBATCH --job-name=extract_bb
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=/home/jhenson3/contrastive/runs_moemb_allvoices/slurm_extract_%j.log
#
# 2026-11-13: moemb_allvoices (job 31542538) completed all 25 epochs but
# crashed on disk-quota while saving its final unconditional checkpoint, so
# train_contrastive_moemb.py never reached its backbone_finetuned.ckpt save.
# This re-derives it from the already-saved top-3 val-loss-ranked checkpoint
# (epoch16, the most recent/closest to convergence) instead of re-training.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate

python /home/jhenson3/contrastive/extract_backbone_from_pl_ckpt.py \
    /home/jhenson3/contrastive/runs_moemb_allvoices/checkpoints/epoch16-val_loss3.4561.ckpt \
    /home/jhenson3/contrastive/runs_moemb_allvoices/backbone_finetuned.ckpt

echo "extraction done -- submitting eval"
sbatch /home/jhenson3/contrastive/submit_eval_moemb_allvoices.sh
