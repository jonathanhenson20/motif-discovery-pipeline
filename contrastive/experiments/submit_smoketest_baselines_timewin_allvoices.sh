#!/bin/bash
#SBATCH --job-name=smoke_bl
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_smoke_bl_%j.log
#
# 2026-11-13: cheap (1 epoch, 2 songs/dataset) smoke test for the new
# --window-unit time / --keep-all-voices plumbing just added to
# m2bert_dataset.py + train_contrastive_m2bert.py/train_contrastive_moemb.py
# -- catches argparse/runtime errors before committing to the real 25-epoch/
# 40-songs-per-dataset jobs (see rl_h10v10_v25noteloss's argparse-error
# first attempt for why this is worth doing first).

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

echo "=== smoke: m2bert timewin ==="
python ~/contrastive/train_contrastive_m2bert.py \
    --out-dir /tmp/smoke_m2bert_timewin --epochs 1 --batch-size 4 \
    --max-songs-per-dataset 2 --num-workers 0 --window-unit time

echo
echo "=== smoke: m2bert allvoices ==="
python ~/contrastive/train_contrastive_m2bert.py \
    --out-dir /tmp/smoke_m2bert_allvoices --epochs 1 --batch-size 4 \
    --max-songs-per-dataset 2 --num-workers 0 --keep-all-voices

echo
echo "=== smoke: moemb timewin ==="
python ~/contrastive/train_contrastive_moemb.py \
    --out-dir /tmp/smoke_moemb_timewin --epochs 1 --batch-size 4 \
    --max-songs-per-dataset 2 --num-workers 0 --window-unit time

echo
echo "=== smoke: moemb allvoices ==="
python ~/contrastive/train_contrastive_moemb.py \
    --out-dir /tmp/smoke_moemb_allvoices --epochs 1 --batch-size 4 \
    --max-songs-per-dataset 2 --num-workers 0 --keep-all-voices

echo
echo "ALL SMOKE TESTS DONE"
rm -rf /tmp/smoke_m2bert_timewin /tmp/smoke_m2bert_allvoices /tmp/smoke_moemb_timewin /tmp/smoke_moemb_allvoices
