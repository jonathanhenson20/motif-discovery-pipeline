#!/bin/bash
#SBATCH --job-name=cl_moe_av
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs_moemb/slurm_moe_av_%j.log
#
# 2026-11-13: polyphonic "keep all voices" variant (same axis as
# PatternGraph's allvoices, and M2BERT's own new allvoices variant -- see
# submit_contrastive_m2bert_allvoices.sh for the full rationale/caveat about
# CP tokenization having no voice feature) applied to MoEmb's contrastive
# fine-tuning for the first time.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16

OUT=~/contrastive/runs_moemb_allvoices
mkdir -p "$OUT"

python ~/contrastive/train_contrastive_moemb.py \
    --out-dir "$OUT" \
    --epochs 25 \
    --batch-size 32 \
    --max-songs-per-dataset 40 \
    --num-workers 0 \
    --keep-all-voices \
    --save-every-n-epochs 5

echo "training done -- submitting eval"
sbatch /home/jhenson3/contrastive/submit_eval_moemb_allvoices.sh
