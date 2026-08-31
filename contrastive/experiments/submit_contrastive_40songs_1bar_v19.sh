#!/bin/bash
#SBATCH --job-name=cl_40songs_1bar_v19
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_40songs_1bar_v19_%j.log
#
# v19: identical to v17 (dpitch-fixed backbone, bb=0.3, head, hard-negatives,
# 12 transforms -- di_pa/ci_pa/fr_seq/fr_single/rt_ra/pr/ci excluded, see
# submit_contrastive_40songs_1bar_v17.sh) EXCEPT --pool attention instead of
# the mean-pooling default -- a learned GlobalAttention gate (single
# Linear(hidden,1)) replaces plain averaging when collapsing per-note
# backbone output into one window embedding.
#
# Motivation: get_embeddings_by_part in urpattern_eval.py documents a
# confirmed real failure mode of mean pooling -- on polyphonic pieces
# (Bach-Invention1), it blends every simultaneous voice's notes together,
# contaminating a motif's embedding with whatever the other voice happens to
# be doing at each repeat. A learned gate could plausibly down-weight that
# contextually instead of needing the hand-engineered per-part workaround.
#
# IMPORTANT for eval: --pool attention means backbone_finetuned.ckpt now
# also contains a pool_state_dict -- urpattern_eval.py's get_embedding/
# get_embeddings_whole_piece must be called with pool=load_pool(ckpt_path)
# (or --pool-ckpts at the CLI level) to actually use it, otherwise they
# silently fall back to mean pooling on a model that wasn't trained with it.
# analyze_transforms.py and extract_annotated_embeddings.py do NOT have this
# wiring yet -- only urpattern_eval.py's main() (get_embedding/
# get_embeddings_whole_piece) does.

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/40songs_1bar_v19
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/40songs_1bar_v19 \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.3 \
    --hard-negatives \
    --exclude-transforms di_pa ci_pa fr_seq fr_single rt_ra pr ci \
    --pool attention
