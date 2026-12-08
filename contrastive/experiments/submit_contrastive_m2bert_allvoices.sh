#!/bin/bash
#SBATCH --job-name=cl_m2b_av
#SBATCH --partition=preempt
#SBATCH --gres=gpu:1
#SBATCH --requeue
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs_m2bert/slurm_m2b_av_%j.log
#
# 2026-11-13: polyphonic "keep all voices" variant (same axis as
# PatternGraph's allvoices -- see submit_contrastive_allvoices_9ds.sh)
# applied to M2BERT's contrastive fine-tuning for the first time. Uses
# allvoices' cleaner (9-dataset, no --diatonic-only) config rather than
# poly_diatonic's confounded one -- see polyphonic_diatonic_ablation_
# results.csv's own labeling ("confounded" vs "no confound"). Needed adding
# --keep-all-voices support to m2bert_dataset.py/train_contrastive_m2bert.py
# -- wires straight through to dataset.py's existing extract_windows'
# keep_all_voices param (already used by the PatternGraph recipe). Note:
# M2BERT/MoEmb's CP tokenizer has no voice/part feature at all (__getitem__
# already discards core_parts), so keep_all_voices here only means "more
# notes per window on genuinely polyphonic datasets," not a model-visible
# per-voice tag -- same caveat as PatternGraph's own allvoices windows,
# which likewise don't tag voice identity in the graph edges either.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
export TORCHDYNAMO_DISABLE=1

OUT=~/contrastive/runs_m2bert_allvoices
mkdir -p "$OUT"

python ~/contrastive/train_contrastive_m2bert.py \
    --out-dir "$OUT" \
    --epochs 25 \
    --batch-size 32 \
    --max-songs-per-dataset 40 \
    --num-workers 0 \
    --keep-all-voices \
    --save-every-n-epochs 5

echo "training done -- submitting eval"
sbatch /home/jhenson3/contrastive/submit_eval_m2bert_allvoices.sh
