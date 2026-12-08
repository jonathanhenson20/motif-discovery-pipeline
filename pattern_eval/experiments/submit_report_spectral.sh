#!/bin/bash
#SBATCH --job-name=rep_spec
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --array=0-7
#SBATCH --output=/scratch/jhenson3/analysis_out/pattern_recognition/report_2026_12/slurm_spectral_%A_%a.log
#
# Mentor status report (2026-12-08): spectral_discovery.py combo mode
# (5-note Otsu baseline, lap segmentation, and the 5-note+lap union that was
# best on tismir) for RL_h10v10 and its CL variants, on the CURRENT BPS data.
#   task = dataset x config     0-3 urpattern   4-7 bps
#   config: raw@4/24  raw@1/12(native)  weighted_padcrop@4/24  weighted_padcrop_hier@4/24
set -euo pipefail
DS=(urpattern urpattern urpattern urpattern bps bps bps bps)
CK=(rl_h10v10 rl_h10v10 rl_h10v10_weighted_padcrop rl_h10v10_weighted_padcrop_hier rl_h10v10 rl_h10v10 rl_h10v10_weighted_padcrop rl_h10v10_weighted_padcrop_hier)
HW=(4 1 4 4 4 1 4 4)
VW=(24 12 24 24 24 12 24 24)
i=$SLURM_ARRAY_TASK_ID
export SPEC_DATASET=${DS[$i]} SPEC_CKPTS=${CK[$i]} SPEC_MODES=combo
export PG_HORIZONTAL_WINDOW_MEASURES=${HW[$i]} PG_VERTICAL_WINDOW=${VW[$i]}
WORKDIR=/home/jhenson3/transformations/pitch_transformations
OUT=/scratch/jhenson3/analysis_out/pattern_recognition/report_2026_12/spectral/${SPEC_DATASET}_${SPEC_CKPTS}_h${HW[$i]}v${VW[$i]}
mkdir -p "$OUT"; export SPEC_OUT_DIR="$OUT"
module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONUNBUFFERED=1
cd "$OUT"
python "$WORKDIR/spectral_discovery.py" 2>&1 | grep --line-buffered -v "mxl timing"
echo "ALL DONE -- results in $OUT"
