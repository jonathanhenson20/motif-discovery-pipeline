#!/bin/bash
#SBATCH --job-name=cl_moe_tw
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs_moemb/slurm_moe_tw_%j.log
#
# 2026-11-13: varied-TIME-span windows (same axis as PatternGraph's
# timewin/timewin_v2/v28, and M2BERT's own new timewin variant -- see
# submit_contrastive_m2bert_timewin.sh) applied to MoEmb's contrastive
# fine-tuning for the first time. train_contrastive_moemb.py reuses
# m2bert_dataset.py/train_contrastive_m2bert.py's CLI unmodified (same
# --window-unit time plumbing added there).

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16

OUT=~/contrastive/runs_moemb_timewin
mkdir -p "$OUT"

python ~/contrastive/train_contrastive_moemb.py \
    --out-dir "$OUT" \
    --epochs 25 \
    --batch-size 32 \
    --max-songs-per-dataset 40 \
    --num-workers 0 \
    --window-unit time \
    --save-every-n-epochs 5

echo "training done -- submitting eval"
sbatch /home/jhenson3/contrastive/submit_eval_moemb_timewin.sh
