#!/bin/bash
#SBATCH --job-name=eval_v26v27
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
# eval jobs run fine on `standard` in minutes, unlike training -- see
# submit_contrastive_v25_noteloss_cpu.sh's note on GPU wait times.
#SBATCH --time=01:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_eval_v26v27_%j.log
#
# v26/v27 retrieval+discovery sweep at 1-bar windows -- these checkpoints
# were trained locally on the laptop (local_train_bundle) and only exist on
# the cluster once scp'd up manually first (see the command handed to the
# user alongside this script). Uses the whole-piece-encoding fix to
# run_window_level (urpattern_eval_concatenated.py, 2026-08-31) -- confirms
# whether either checkpoint beats frozen tismir's 1-bar numbers
# (ARI 0.271, mAP 0.472, MRR 0.754, pwF1 0.577, Occ 0.315).
#
# NOTE: intentionally do NOT set OMP_NUM_THREADS/MKL_NUM_THREADS here --
# window_level_26avg.py already calls torch.set_num_threads(1) itself
# (these are tiny per-window/per-piece graphs, not batched training), and
# stacking an external 16-thread env var on top of that internal limit
# risks the same catastrophic thread-contention slowdown documented in
# train_contrastive.py.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate

cd ~/transformations/pitch_transformations
export WL_CKPTS=v26,v27
export WL_WINDOWS=1bar
export WL_OUT_DIR=~/contrastive/runs/wl_v26v27_1bar
mkdir -p "$WL_OUT_DIR"

python -u window_level_26avg.py
