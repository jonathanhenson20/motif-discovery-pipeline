#!/bin/bash
#SBATCH --job-name=enc_ctx
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A100:1
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=/scratch/jhenson3/analysis_out/pattern_recognition/slurm_enc_ctx_%j.log
# NOTE: the --output directory must ALREADY exist -- slurm opens this file before
# the script body runs, so it can never point inside a dir we mkdir below.
#
# Encoding-context comparison, 26-piece qualifying set.
#
#   encodings : per_window (current) | whole_piece | padded (+/-4 beats)
#   windows   : 1bar | 5note          (1-beat excluded -- Occ-F 0.118 vs 0.338)
#   formats   : per_window | merge_runs | merge_gap1
#   ckpts     : pretrain | v19
#
# Isolates what the encoder could SEE when computing each note's embedding.
# Pooling is held identical across all three encodings (load_pool's attention
# gate), so nothing but context varies -- get_embeddings_padded_context gained
# an optional `pool` argument for this; passing pool=None reproduces its old
# hardcoded mean exactly.
#
# Whole-piece was previously rejected for diluting Intra-motif similarity on v8,
# but that is a window-level metric measured only on labelled windows. Its actual
# motivation -- boundary phase alignment -- is precisely what Occ-F is sensitive
# to, and it has never been scored against Est/Occ/3L.

set -euo pipefail

WORKDIR=/home/jhenson3/transformations/pitch_transformations
OUT=/scratch/jhenson3/analysis_out/pattern_recognition/encoding_context
mkdir -p "$OUT"

module load gcc
source ~/RAModel/.venv/bin/activate

cd "$OUT"
python "$WORKDIR/encoding_context_compare.py" 2>&1 | grep -v "mxl timing"

echo
echo "ALL DONE -- results in $OUT"
