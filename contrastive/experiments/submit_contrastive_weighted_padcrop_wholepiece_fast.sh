#!/bin/bash
#SBATCH --job-name=cl_wp_wp_fast
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_wp_wholepiece_fast_%j.log
#
# 2026-11-03: faster-scope replacement for submit_contrastive_weighted_
# padcrop_wholepiece.sh (killed -- at the observed rate, ~14s/step on epoch
# 0, the full 25-epoch/40-songs-per-dataset run would have taken ~21 HOURS,
# far past its 12h budget; would've been killed around epoch 13-14 anyway).
# Same architecture/flags, just much smaller scope to actually finish:
#   --max-songs-per-dataset 10 (was 40, ~4x fewer windows)
#   --epochs 10 (was 25)
# Expected ~2h total (vs ~21h at full scope) -- still a real, if smaller,
# fine-tuning run on the same pad-whole-piece recipe; not a toy/smoke test.
# Separate output dir/checkpoint name (10songs_... / weighted_padcrop_
# wholepiece_fast) so it's never confused with a future full-scope attempt.

set -euo pipefail
module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16

OUT=~/contrastive/runs/10songs_weighted_padcrop_wholepiece_fast
mkdir -p "$OUT"

python ~/contrastive/train_contrastive.py \
    --out-dir "$OUT" \
    --epochs 10 --batch-size 64 --num-workers 4 --max-songs-per-dataset 10 \
    --backbone-lr-scale 0.3 --hard-negatives --pool attention \
    --window-unit notes --n-notes-weighted \
    --pad-whole-piece --note-pad-mode real --max-windows-per-song 40 \
    --save-every-n-epochs 2

echo "training done -- submitting eval"
sbatch /home/jhenson3/contrastive/submit_eval_weighted_padcrop_wholepiece_fast.sh
