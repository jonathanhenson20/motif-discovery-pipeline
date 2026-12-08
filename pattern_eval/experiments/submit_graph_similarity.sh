#!/bin/bash
#SBATCH --job-name=graph_sim
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --array=0-3
#SBATCH --output=/scratch/jhenson3/analysis_out/pattern_recognition/slurm_graph_sim_%A_%a.log
# NOTE: --output must point at a directory that ALREADY exists.
#
# graph_similarity_discovery.py: window x window similarity from OT (w), GW,
# FGW, bipartite GED, WL kernel and NetLSD over the model's SELECTED edges,
# vs the pooled-cosine control ('pool|otsu' row); every similarity clustered
# by Otsu+avg linkage AND kNN-20 eigengap spectral.
#   0  urpattern  tismir  selected edges   5,8-note
#   1  bps        tismir  selected edges   5-note    (hyu56 fixed BPS-Motif upload,
#   2  bps        tismir  selected edges   8-note     keep_short_notes; BPS best fixed size = 8)
#   3  urpattern  tismir  CANDIDATE edges  5-note    sanity control: induced
#                 candidate subgraphs are ~complete, structure should add ~nothing
# BPS split by window size: pieces are 1.2k-8.6k notes, ~4 h of OT/GED alone.
# tismir only: weighted_padcrop has tracked tismir within ~0.005 Occ-F everywhere.

set -euo pipefail

DATASETS=(urpattern bps bps urpattern)
EDGES=(sel sel sel cand)
NOTES=("5,8" "5" "8" "5")
export SPEC_DATASET=${DATASETS[$SLURM_ARRAY_TASK_ID]}
export SPEC_CKPTS=tismir
export GS_EDGES=${EDGES[$SLURM_ARRAY_TASK_ID]}
export GS_WIN_NOTES=${NOTES[$SLURM_ARRAY_TASK_ID]}
export GS_NJOBS=$SLURM_CPUS_PER_TASK

WORKDIR=/home/jhenson3/transformations/pitch_transformations
OUT=/scratch/jhenson3/analysis_out/pattern_recognition/graph_similarity/${SPEC_DATASET}_${SPEC_CKPTS}_${GS_EDGES}_${GS_WIN_NOTES//,/-}note
mkdir -p "$OUT"
export SPEC_OUT_DIR="$OUT"

module load gcc
source ~/RAModel/.venv/bin/activate

# OT/GED solves are parallelised by joblib processes; keep BLAS single-threaded per worker
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

cd "$OUT"
python "$WORKDIR/graph_similarity_discovery.py" 2>&1 | grep --line-buffered -v "mxl timing"

echo
echo "ALL DONE -- results in $OUT"
