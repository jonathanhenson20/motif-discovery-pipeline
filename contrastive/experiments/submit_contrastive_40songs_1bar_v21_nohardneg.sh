#!/bin/bash
#SBATCH --job-name=cl_40songs_1bar_v21_nohn
#SBATCH --partition=gpu
#SBATCH --account=nsfmlw2026
#SBATCH --gres=gpu:A100:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_40songs_1bar_v21_nohardneg_%j.log
#
# Companion to submit_contrastive_40songs_1bar_v21.sh, run simultaneously to
# separate two hypotheses for the v19/v20 pitch-invariance regression:
#   v21           -- keep --hard-negatives, drop pitch_mean from its stat
#                    space (--hard-neg-drop-pitch-mean): tests whether it's
#                    SPECIFICALLY the pitch_mean axis in hard-neg batching
#                    fighting the pitch-transform positives.
#   v21_nohardneg -- drop --hard-negatives entirely (plain shuffled
#                    batches): tests whether hard-negative mining in
#                    general is the problem, regardless of which stats it
#                    uses.
# Same --exclude-transforms list, backbone-lr-scale, epochs, batch-size as
# v20/v21 otherwise, so all three (v20, v21, v21_nohardneg) differ by
# exactly one axis each vs. v20.

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/40songs_1bar_v21_nohardneg
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/40songs_1bar_v21_nohardneg \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.3 \
    --exclude-transforms di_pa ci_pa fr_seq fr_single rt_ra pr ci fr_trunc_head fr_trunc_tail pa_ra_an \
    --pool attention
