#!/bin/bash
#SBATCH --job-name=bl_m2bert
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=/scratch/jhenson3/analysis_out/pattern_recognition/slurm_bl_m2bert_%j.log
# NOTE: --output must point at a directory that ALREADY exists.
#
# BASELINE 3 of 3: M2BERT (Wang & Su, ISMIR 2025), "Modern MidiBERT" -- a
# transformer pretrained on symbolic MIDI with token-denoising and pianoroll
# prediction. Not motif-specific, not contrastive.
#
# Swaps ONLY the encoder: M2BERT per-note embeddings run through the SAME
# downstream pipeline as ours (5-note windows, mean pool, mean-centred cosine,
# Otsu, average-linkage clustering, mir_eval.pattern), so any difference is
# attributable to the representation rather than the discovery method.
#
# Setup already done:
#   repo  /scratch/jhenson3/baselines/M2BERT-main
#   ckpt  /scratch/jhenson3/baselines/m2bert_ckpt/model_best.ckpt  (749MB, via
#         the LFS media endpoint -- the plain raw.githubusercontent URL returns
#         a 134-byte LFS POINTER, not the model; sha256 verified against it)
#   dict  bundled in the repo at data_creation/prepare_data/dict/CP.pkl
#   deps  xlrd pip-installed; miditoolkit/transformers/mido/music21 already present
#   ModernBERT-base config is fetched from HuggingFace at runtime (network OK).
#
# Runs on CPU. Compare against:
#   ours 5-note        Est 0.776 / Occ 0.344 / 3L 0.354, 24/26
#   SIATECCompress-BB  Est 0.502 / Occ 0.296 / 3L 0.227, 22/26
#   VMO                Est 0.510 / Occ 0.136 / 3L 0.133, 21/26

set -euo pipefail

WORKDIR=/home/jhenson3/transformations/pitch_transformations
OUT=/scratch/jhenson3/analysis_out/pattern_recognition/baseline_m2bert
mkdir -p "$OUT"

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

export M2B_LAYER=-1        # last hidden layer
export M2B_NOTES=5         # match our best window size
export M2B_MIN_AGREE=0.0   # report alignment per piece rather than skipping

cd "$OUT"
python "$WORKDIR/baseline_m2bert.py" 2>&1 | grep -v "mxl timing"

echo
echo "ALL DONE -- results in $OUT"
