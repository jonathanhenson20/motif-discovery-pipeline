#!/bin/bash
#SBATCH --job-name=cl_40songs_1bar_v19_barlow
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_40songs_1bar_v19_barlow_%j.log
#
# v19_barlow: v19's exact recipe (dpitch-fixed backbone, bb=0.3, head,
# attention pooling, same 13-transform set -- di_pa/ci_pa/fr_seq/fr_single/
# rt_ra/pr/ci excluded, see submit_contrastive_40songs_1bar_v19.sh) with
# ONE change: --loss barlow instead of the InfoNCE default, for a controlled
# InfoNCE-vs-Barlow-Twins comparison (same backbone, same dataset/transform
# pipeline, same hyperparameters -- only the contrastive objective differs).
#
# --hard-negatives is dropped: it's InfoNCE-specific (there's nothing to make
# "hard" among negatives Barlow Twins never uses -- it prevents collapse via
# the redundancy-reduction term instead). train_contrastive.py errors out if
# --loss barlow is combined with --hard-negatives, so this isn't a choice,
# it's required. This is the one respect in which this isn't a perfectly
# isolated single-variable change vs v19 -- note that when writing up results.
#
# Uses the SAME stale-vs-current-code fix already applied for v17+: do NOT
# confuse this with the old, unrelated ~/transformations/pitch_transformations/
# train_barlow.py + ~/runs/barlow_melody/encoder_barlow.ckpt (2026-06-28) --
# that script points at the OLD pre-dpitch backbone
# (graph_edge_pretrain/epoch39...) and uses a completely different dataset/
# augmentation pipeline (contrastive_graph.py's ContrastiveGraphDataset, not
# this repo's dataset.py TRANSFORMS taxonomy). Its results are NOT comparable
# to v19 and should not be cited as "Barlow Twins" in the paper -- this run is.

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/40songs_1bar_v19_barlow
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/40songs_1bar_v19_barlow \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.3 \
    --loss barlow \
    --exclude-transforms di_pa ci_pa fr_seq fr_single rt_ra pr ci \
    --pool attention
