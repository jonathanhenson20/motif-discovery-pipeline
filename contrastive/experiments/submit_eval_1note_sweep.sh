#!/bin/bash
#SBATCH --job-name=eval_1note
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
# eval jobs run fine on `standard` in minutes -- see submit_contrastive_v25_noteloss_cpu.sh
#SBATCH --time=01:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_eval_1note_%j.log
#
# 1-note sweep (tismir/v24/v25) -- the project's new standing default for
# pattern-discovery evals (2026-08-31), rerun with the whole-piece-encoding
# fix to run_window_level (2026-08-31). Last 1-note run (BEFORE the fix)
# returned Occ-F 0.000 across all 26 pieces on the old per-window-graph
# encoding; this checks whether that collapse is actually resolved at full
# scale, not just on the single-piece smoke test (which went from 2 to 5
# discovered clusters). v26/v27 aren't included here -- they only exist on
# the laptop bundle; rerun the same WL_WINDOWS=1note sweep there separately.
#
# Do NOT set OMP_NUM_THREADS/MKL_NUM_THREADS -- window_level_26avg.py already
# calls torch.set_num_threads(1) itself; stacking an external thread count
# on top risks the same catastrophic contention documented in train_contrastive.py.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate

cd ~/transformations/pitch_transformations
export WL_CKPTS=tismir,v24,v25
export WL_WINDOWS=1note
export WL_OUT_DIR=~/contrastive/runs/wl_1note_sweep
mkdir -p "$WL_OUT_DIR"

python -u window_level_26avg.py
