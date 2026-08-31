#!/bin/bash
#SBATCH --job-name=enc_ctx_cpu
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --output=/scratch/jhenson3/analysis_out/pattern_recognition/slurm_enc_ctx_cpu_%j.log
# NOTE: the --output directory must ALREADY exist -- slurm opens this file before
# the script body runs, so it can never point inside a dir we mkdir below.
#
# CPU version of submit_encoding_context.sh -- identical work, no GPU request.
#
# Why: all three A100 nodes (bhg0052/0054/0056) are held by 5-day jobs, so the
# gpu-partition version estimated a start ~1.5 days out. The 18 idle GPU nodes
# are K80/K20 with CUDA 11.0 drivers this PyTorch build cannot use, so asking
# for "any GPU" would land on an incompatible node rather than help.
#
# This job does not really need a GPU: the graphs are small, the GNN is small,
# and build_candidates is Python-loop bound on CPU either way. urpattern_eval's
# DEVICE is `cuda if torch.cuda.is_available() else cpu`, so it falls back with
# no code change.

set -euo pipefail

WORKDIR=/home/jhenson3/transformations/pitch_transformations
OUT=/scratch/jhenson3/analysis_out/pattern_recognition/encoding_context
mkdir -p "$OUT"

module load gcc
source ~/RAModel/.venv/bin/activate

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

cd "$OUT"
python "$WORKDIR/encoding_context_compare.py" 2>&1 | grep -v "mxl timing"

echo
echo "ALL DONE -- results in $OUT"
