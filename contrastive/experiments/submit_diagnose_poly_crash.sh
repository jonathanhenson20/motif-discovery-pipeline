#!/bin/bash
#SBATCH --job-name=diag_poly
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_diag_poly_%j.log
#
# Pinpoints the exact window/song causing job 31487971's crash
# (IndexError: index out of range in self, in an nn.Embedding forward
# inside graph_frontend's node adapters). pos/dur are hard-clamped
# regardless of input (_quantize), so this specifically hunts for
# out-of-range pitch values and degenerate bar_beats across every window
# the same recipe builds, reproducing __getitem__ with a try/except so it
# reports the culprit instead of dying.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=1

cd /home/jhenson3/contrastive
python3 diagnose_poly_crash.py
