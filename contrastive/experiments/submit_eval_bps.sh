#!/bin/bash
#SBATCH --job-name=eval_bps
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_eval_bps_%j.log
#
# Mentor priority #3: discovery + retrieval on the BPS-motif dataset (32
# Beethoven sonata movements, converted into our URPattern piece_dict +
# _ann.tsv format this session -- see convert_bps_to_urpattern_format.py --
# and already smoke-tested through the real torch/ramodel pipeline, 32/32
# clean). Zero code changes needed: discover_ours.py takes piece names as
# positional args (falls back to QUALIFYING_26 only when none given), and
# evaluate_pattern_retrieval.py's --pieces takes a plain comma list.
#
# Runs the SAME 5-checkpoint set as the main URPattern summary table
# (tismir/v25/v28/weighted_padcrop/relevant_padcrop), so BPS numbers land
# directly comparable to the existing 26-piece results. Discovery writes to
# a SEPARATE results/discovery_bps/ root (not results/discovery/) so this
# doesn't overwrite the URPattern discovery results for the same checkpoint
# names.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle
export DISC_OUT_DIR=results/discovery_bps

cd "$EVAL_ROOT/code"

BPS_PIECES=$(python3 -c "print(','.join(f'BPS-{i:02d}' for i in range(1,33)))")

echo "=== discovery (BPS, 32 pieces) ==="
ENC_CKPTS=tismir,v25,v28,weighted_padcrop,relevant_padcrop python discover_ours.py $(python3 -c "print(' '.join(f'BPS-{i:02d}' for i in range(1,33)))")

# Checkpoint paths mirror encoding_context_compare.py's _KNOWN registry exactly
# (NOT a uniform naming scheme -- tismir uses its own epoch-numbered filename,
# weighted_padcrop/relevant_padcrop live under ~/contrastive/runs/ directly
# rather than under checkpoints/).
declare -A CKPT=(
  [tismir]="$EVAL_ROOT/checkpoints/tismir/epoch37-step357826-val_loss3.4517.ckpt"
  [v25]="$EVAL_ROOT/checkpoints/v25/backbone_finetuned.ckpt"
  [v28]="$EVAL_ROOT/checkpoints/v28/backbone_finetuned.ckpt"
  [weighted_padcrop]="/home/jhenson3/contrastive/runs/40songs_weighted_padcrop/backbone_finetuned.ckpt"
  [relevant_padcrop]="/home/jhenson3/contrastive/runs/40songs_relevant_padcrop/backbone_finetuned.ckpt"
)

for name in tismir v25 v28 weighted_padcrop relevant_padcrop; do
  echo "=== retrieval: $name (BPS, 32 pieces) ==="
  python evaluate_pattern_retrieval.py \
      --checkpoint "${CKPT[$name]}" \
      --cfg "$EVAL_ROOT/checkpoints/tismir/config.yaml" \
      --pieces "$BPS_PIECES" \
      --output_dir "results/retrieval/bps_patterngraph_${name}"
done

echo
echo "ALL DONE -- discovery in results/discovery_bps/<name>/, retrieval in results/retrieval/bps_patterngraph_<name>/"
