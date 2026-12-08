#!/bin/bash
#SBATCH --job-name=rep_native
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --array=0-1
#SBATCH --output=/scratch/jhenson3/analysis_out/pattern_recognition/report_2026_12/slurm_native_%A_%a.log
#
# Mentor status report (2026-12-08). discover_ours.py (the pipeline behind
# rl_h10v10_results.csv) for raw RL_h10v10 at its NATIVE candidate-edge window
# (1 bar / 12 bins, per its config.yaml). Every earlier rl_h10v10 eval used the
# tismir default 4 bars / 24 bins. urpattern_eval_concatenated.build_graph now
# reads PG_HORIZONTAL_WINDOW_MEASURES / PG_VERTICAL_WINDOW.
#   0 = URPattern-26   1 = BPS-32
set -euo pipefail
module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle
export PG_HORIZONTAL_WINDOW_MEASURES=1 PG_VERTICAL_WINDOW=12
cd "$EVAL_ROOT/code"
if [ "$SLURM_ARRAY_TASK_ID" = 0 ]; then
  DISC_OUT_DIR=results/discovery_native ENC_CKPTS=rl_h10v10,rl_h10v10_weighted_padcrop_hier python discover_ours.py
else
  BPS=$(python3 -c "print(' '.join(f'BPS-{i:02d}' for i in range(1,33)))")
  DISC_OUT_DIR=results/discovery_bps_native ENC_CKPTS=rl_h10v10,rl_h10v10_weighted_padcrop_hier python discover_ours.py $BPS
fi
echo ALL DONE
