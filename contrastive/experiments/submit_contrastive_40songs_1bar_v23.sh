#!/bin/bash
#SBATCH --job-name=cl_40songs_1bar_v23
#SBATCH --partition=gpu
#SBATCH --account=nsfmlw2026
#SBATCH --gres=gpu:A100:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_40songs_1bar_v23_%j.log
#
# v23: v19's EXACT recipe (hard-negatives kept, --pool attention, same
# epochs/batch-size/backbone-lr-scale, same base exclude list: di_pa ci_pa
# fr_seq fr_single rt_ra pr ci -- crucially KEEPING fr_trunc_head,
# fr_trunc_tail, pa_ra_an, which v20/v21/v21_nohardneg/v22 all additionally
# excluded), with ONLY ONE change: pa -> pa_chromatic, same swap v22 tested.
#
# Motivation: v19 is the best-performing checkpoint on the actual
# pattern-discovery task (ARI/pairwise-F1 on Bach-CelloSuite and
# Debussy-Syrinx) among everything trained so far -- v20 through v22 all
# regress on Debussy specifically, and that regression's version boundary
# lines up exactly with v20 additionally excluding fr_trunc_head/
# fr_trunc_tail/pa_ra_an from training, NOT with the hard-negative changes
# v21/v21_nohardneg tested (v21 keeps hard-negatives and is the WORST
# checkpoint on both pieces; v21_nohardneg drops them and ties v19 on Bach --
# that ordering rules out hard-negative mining as the driver). v23 isolates
# whether the pa_chromatic invariance fix can be had WITHOUT the downstream
# clustering regression, by not touching the fragmentation-transform
# exclusions v20+ introduced.

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/40songs_1bar_v23
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/40songs_1bar_v23 \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.3 \
    --hard-negatives \
    --exclude-transforms di_pa ci_pa fr_seq fr_single rt_ra pr ci pa \
    --pool attention
