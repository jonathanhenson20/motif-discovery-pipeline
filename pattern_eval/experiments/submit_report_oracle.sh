#!/bin/bash
#SBATCH --job-name=rep_oracle
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-5
#SBATCH --output=/scratch/jhenson3/analysis_out/pattern_recognition/report_2026_12/slurm_oracle_%A_%a.log
#
# Mentor status report (2026-12-08): oracle_boundaries.py ceilings (perfect
# grouping, true spans) for RL_h10v10, to compare with the tismir ceilings.
#   task = dataset x config   0-2 urpattern  3-5 bps
#   config: raw@4/24  raw@1/12(native)  weighted_padcrop_hier@4/24
set -euo pipefail
i=$SLURM_ARRAY_TASK_ID
d=$((i / 3)); c=$((i % 3))
DS=(urpattern bps); CK=(rl_h10v10 rl_h10v10 rl_h10v10_weighted_padcrop_hier); HW=(4 1 4); VW=(24 12 24)
export SPEC_DATASET=${DS[$d]} SPEC_CKPTS=${CK[$c]} OR_WIN_NOTES="5,8"
export PG_HORIZONTAL_WINDOW_MEASURES=${HW[$c]} PG_VERTICAL_WINDOW=${VW[$c]}
WORKDIR=/home/jhenson3/transformations/pitch_transformations
OUT=/scratch/jhenson3/analysis_out/pattern_recognition/report_2026_12/oracle/${SPEC_DATASET}_${SPEC_CKPTS}_h${HW[$c]}v${VW[$c]}
mkdir -p "$OUT"; export SPEC_OUT_DIR="$OUT"
module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
cd "$OUT"
python "$WORKDIR/oracle_boundaries.py" 2>&1 | grep --line-buffered -v "mxl timing"
echo "ALL DONE -- results in $OUT"
