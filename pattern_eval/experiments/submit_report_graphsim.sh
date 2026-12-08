#!/bin/bash
#SBATCH --job-name=rep_gsim
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --array=0-8
#SBATCH --output=/scratch/jhenson3/analysis_out/pattern_recognition/report_2026_12/slurm_gsim_%A_%a.log
#
# Mentor status report (2026-12-08): the two graph similarities that beat
# pooled cosine on tismir (Wasserstein over note embeddings; bipartite GED,
# edge cost 0.5/1), plus the pooled-cosine control, for RL_h10v10.
#   task = config x window-set
#     config  0-2 raw@4/24   3-5 raw@1/12(native)   6-8 weighted_padcrop_hier@4/24
#     window  urpattern 5,8-note | bps 5-note | bps 8-note
set -euo pipefail
i=$SLURM_ARRAY_TASK_ID
c=$((i / 3)); w=$((i % 3))
CK=(rl_h10v10 rl_h10v10 rl_h10v10_weighted_padcrop_hier); HW=(4 1 4); VW=(24 12 24)
DS=(urpattern bps bps); NOTES=("5,8" "5" "8")
export SPEC_DATASET=${DS[$w]} SPEC_CKPTS=${CK[$c]}
export PG_HORIZONTAL_WINDOW_MEASURES=${HW[$c]} PG_VERTICAL_WINDOW=${VW[$c]}
export GS_EDGES=sel GS_WIN_NOTES=${NOTES[$w]} GS_METHODS=w,ged GS_GED_TAUS=0.5,1 GS_CLUSTER=otsu
export GS_NJOBS=$SLURM_CPUS_PER_TASK
WORKDIR=/home/jhenson3/transformations/pitch_transformations
OUT=/scratch/jhenson3/analysis_out/pattern_recognition/report_2026_12/graph_similarity/${SPEC_DATASET}_${SPEC_CKPTS}_h${HW[$c]}v${VW[$c]}_${GS_WIN_NOTES//,/-}note
mkdir -p "$OUT"; export SPEC_OUT_DIR="$OUT"
module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "$OUT"
python "$WORKDIR/graph_similarity_discovery.py" 2>&1 | grep --line-buffered -v "mxl timing"
echo "ALL DONE -- results in $OUT"
