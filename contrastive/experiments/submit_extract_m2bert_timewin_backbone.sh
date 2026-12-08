#!/bin/bash
#SBATCH --job-name=extract_bb
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=/home/jhenson3/contrastive/runs_m2bert_timewin/slurm_extract_%j.log
#
# 2026-11-14: m2bert_timewin (job 31545398) reached epoch 20/25 on the P100
# (GPU fix confirmed working -- 67s/epoch vs ~31min/epoch on CPU) before
# dying on disk quota again mid-checkpoint-save. epoch20's checkpoint file
# is corrupt (interrupted mid-copy); epoch19-val_loss0.0290.ckpt is intact
# and nearly identical in quality (val_loss 0.0290 vs 0.0269), so recover
# from that instead of retraining.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate

python /home/jhenson3/contrastive/extract_backbone_from_pl_ckpt.py \
    /home/jhenson3/contrastive/runs_m2bert_timewin/checkpoints/epoch19-val_loss0.0290.ckpt \
    /home/jhenson3/contrastive/runs_m2bert_timewin/backbone_finetuned.ckpt

echo "extraction done -- submitting eval"
sbatch /home/jhenson3/contrastive/submit_eval_m2bert_timewin.sh
