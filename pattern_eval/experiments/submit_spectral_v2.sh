#!/bin/bash
#SBATCH --job-name=spectral_v2
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --array=0-7
#SBATCH --output=/scratch/jhenson3/analysis_out/pattern_recognition/slurm_spectral_v2_%A_%a.log
# NOTE: --output must point at a directory that ALREADY exists.
#
# spectral_discovery.py, second round: URPattern-26 + BPS-motif-32, with full
# Est/Occ/3L P/R/F1 (round 1 only kept F1). Supersedes submit_spectral_combo.sh.
#   task = dataset x checkpoint x mode
#     0-3 urpattern   4-7 bps
#     even = win    -- Otsu vs spectral(eigengap) on 3/4/5/6/8/10-note windows
#     odd  = combo  -- 5-note Otsu, lap (eigengap K and K=8) x heuristics, union
#   tismir = 0,1,4,5   weighted_padcrop = 2,3,6,7
# BPS uses the lap configs picked on URPattern as-is (no re-tuning on BPS).
# After all 8 finish:  python3 summarize_spectral.py   (stdlib only, login-node safe)

set -euo pipefail

DATASETS=(urpattern urpattern urpattern urpattern bps bps bps bps)
CKPTS=(tismir tismir weighted_padcrop weighted_padcrop tismir tismir weighted_padcrop weighted_padcrop)
MODES=(win combo win combo win combo win combo)
export SPEC_DATASET=${DATASETS[$SLURM_ARRAY_TASK_ID]}
export SPEC_CKPTS=${CKPTS[$SLURM_ARRAY_TASK_ID]}
export SPEC_MODES=${MODES[$SLURM_ARRAY_TASK_ID]}
export SPEC_WIN_NOTES="3,4,5,6,8,10"
export SPEC_WIN_KNN=20
export SPEC_WIN_KS=eig

WORKDIR=/home/jhenson3/transformations/pitch_transformations
OUT=/scratch/jhenson3/analysis_out/pattern_recognition/spectral_discovery/v2/${SPEC_DATASET}_${SPEC_CKPTS}_${SPEC_MODES}
mkdir -p "$OUT"
export SPEC_OUT_DIR="$OUT"

module load gcc
source ~/RAModel/.venv/bin/activate

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTHONUNBUFFERED=1

cd "$OUT"
python "$WORKDIR/spectral_discovery.py" 2>&1 | grep --line-buffered -v "mxl timing"

echo
echo "ALL DONE -- results in $OUT"
