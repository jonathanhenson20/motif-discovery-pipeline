#!/bin/bash
#SBATCH --job-name=cl_40songs_1bar_v12_nohardneg
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_40songs_1bar_v12_nohardneg_%j.log
#
# Ablation of v12 (submit_contrastive_40songs_1bar_v12.sh): identical recipe
# (chunk-bars 1, backbone-lr-scale 0.3, no-proj-head, same data/epochs/
# batch-size/max-songs-per-dataset) with ONLY --hard-negatives removed --
# isolates hard-negative batch mining as the single variable under test.
#
# Motivation: v12 (with hard negatives) shows higher precision but notably
# worse recall than v9 (without hard negatives) on the same URPattern
# annotated benchmark, and the multiscale sweep's intra/inter gap numbers
# are consistent with v12's embedding space being LESS separated for
# several pieces, not more. Hypothesis: offline stat-based hard-negative
# batching (forcing the encoder to distinguish windows that are
# surface-similar in note-stats but musically different) may be pushing
# real motif VARIANTS apart along with the genuine surface-similar
# negatives it targets, since real recurring motifs often also look
# "surface similar but not identical." Removing only this flag, holding
# everything else in v12's (otherwise clearly good -- no-proj-head fixed a
# real frozen-backbone blind spot) recipe constant, tests that directly.

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/40songs_1bar_v12_nohardneg
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/40songs_1bar_v12_nohardneg \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.3 \
    --no-proj-head
