#!/bin/bash
#SBATCH --job-name=cl_m2b_tw
#SBATCH --partition=preempt
#SBATCH --gres=gpu:1
#SBATCH --requeue
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs_m2bert/slurm_m2b_tw_%j.log
#
# 2026-11-13: varied-TIME-span windows (same axis as PatternGraph's
# timewin/timewin_v2/v28 -- see submit_contrastive_timewin_v2.sh) applied to
# M2BERT's contrastive fine-tuning for the first time. Needed adding
# --window-unit time support to m2bert_dataset.py/train_contrastive_m2bert.py
# (previously bars/notes only) -- wires straight through to dataset.py's
# existing extract_time_windows(), same function train_contrastive.py's
# PatternGraph recipe already uses, with its own defaults (min_beats=1.0,
# max_bars=3.0, min_notes=2, max_rest_fraction=0.5).

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
export TORCHDYNAMO_DISABLE=1

OUT=~/contrastive/runs_m2bert_timewin
mkdir -p "$OUT"

python ~/contrastive/train_contrastive_m2bert.py \
    --out-dir "$OUT" \
    --epochs 25 \
    --batch-size 32 \
    --max-songs-per-dataset 40 \
    --num-workers 0 \
    --window-unit time \
    --save-every-n-epochs 5

echo "training done -- submitting eval"
sbatch /home/jhenson3/contrastive/submit_eval_m2bert_timewin.sh
