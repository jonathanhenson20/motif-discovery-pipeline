#!/bin/bash
#SBATCH --job-name=win_overlap
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/jhenson3/analysis_out/pattern_recognition/slurm_win_overlap_%j.log
#
# window_overlap_diagnostic.py: do the windows the current discovery pipeline
# outputs overlap the ground truth at all? Reads saved discovery_patterns.json
# (rl_h10v10, hier, MoEmb; URPattern + BPS new data) -- no model, no GPU.

set -euo pipefail
module load gcc
source ~/RAModel/.venv/bin/activate
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle
export WO_OUT_DIR=/scratch/jhenson3/analysis_out/pattern_recognition/window_overlap
export PYTHONUNBUFFERED=1
mkdir -p "$WO_OUT_DIR"
python /home/jhenson3/transformations/pitch_transformations/window_overlap_diagnostic.py 2>&1 | grep --line-buffered -v "mxl timing"
