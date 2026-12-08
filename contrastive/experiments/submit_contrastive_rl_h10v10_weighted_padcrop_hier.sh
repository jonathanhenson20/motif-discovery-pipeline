#!/bin/bash
#SBATCH --job-name=cl_rl_wpch
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_rl_wpch_%j.log
#
# 2026-11-13: weighted_padcrop's exact recipe (see
# submit_contrastive_rl_h10v10_weighted_padcrop.sh) PLUS --transform-weight-
# table, the hierarchical/soft-target contrastive weighting built this
# session (see dataset.py's TRANSFORM_CL_WEIGHT, module.py's
# _info_nce_weighted) -- scales each window's InfoNCE contribution by how
# close the RL_h10v10 backbone's OWN embedding space already treats that
# transform's positive, instead of forcing every transform to the identical
# flat target. Requires submit_measure_transform_similarity_rl_h10v10.sh to
# have already written ~/contrastive/weights_rl_h10v10.json (this script is
# meant to be launched BY that one, not standalone).
#
# A/B baseline: flat-InfoNCE rl_h10v10_weighted_padcrop already in
# rl_h10v10_results.csv -- 26-piece shared Hard F1 0.4813 vs raw backbone
# 0.4717 (a modest +0.0096 gain). This tests whether the hierarchical
# weighting widens that gap.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16

WEIGHTS=~/contrastive/weights_rl_h10v10.json
if [ ! -f "$WEIGHTS" ]; then
    echo "ERROR: $WEIGHTS not found -- run submit_measure_transform_similarity_rl_h10v10.sh first" >&2
    exit 1
fi

OUT=~/contrastive/runs/rl_h10v10_weighted_padcrop_hier
mkdir -p "$OUT"

python ~/contrastive/train_contrastive.py \
    --out-dir "$OUT" \
    --pretrain-dir /gpfs/fs2/scratch/jhenson3/local_eval_bundle/checkpoints/RL_h10v10 \
    --epochs 25 --batch-size 128 --num-workers 4 --max-songs-per-dataset 40 \
    --backbone-lr-scale 0.3 --hard-negatives --pool attention \
    --window-unit notes --n-notes-weighted \
    --note-pad-fraction 0.5 --note-pad-mode transform_crop \
    --transform-weight-table "$WEIGHTS" \
    --save-every-n-epochs 5

echo "training done -- submitting eval"
sbatch /home/jhenson3/contrastive/submit_eval_rl_h10v10_weighted_padcrop_hier.sh
