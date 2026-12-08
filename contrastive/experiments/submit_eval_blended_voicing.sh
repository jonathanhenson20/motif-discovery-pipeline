#!/bin/bash
#SBATCH --job-name=eval_blended
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_eval_blended_%j.log
#
# 2026-11-03: tests whether "blended" voicing (true simultaneous onset
# order, matching how keep-all-voices TRAINING windows are built) closes the
# gap vs "concatenated" (re-times voice 2 to start after voice 1 ends -- an
# artificial, non-simultaneous reconstruction) for the three polyphonic
# checkpoints, which previously showed Occ-F ~0.29-0.31, below weighted_
# padcrop's ~0.335/0.30 (26-piece/BPS) -- every prior discovery eval for
# these three used concatenated (the hardcoded discover_ours.py default
# until this session), i.e. a representation mismatched with training.
# Fixed to thread ENC_VOICES through properly (see discover_ours.py's own
# comment on the fix). Written to a separate output dir so the existing
# concatenated-voicing numbers aren't overwritten.
#
# weighted_padcrop included as a control: it's single-voice (melody-
# extracted, not keep-all-voices), so blended/concatenated/split are
# identical for it -- if its blended number differs at all from its
# existing concatenated number, something is wrong with the fix itself, not
# with the voicing hypothesis.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle

cd "$EVAL_ROOT/code"

CKPTS="poly_diatonic,allvoices,poly_diatonic_moredata,weighted_padcrop"
BPS_ALL32_SPACE=$(python3 -c "print(' '.join(f'BPS-{i:02d}' for i in range(1,33)))")

echo "=== blended voicing, 26-piece URPattern set ==="
export ENC_VOICES=blended
export DISC_OUT_DIR=results/discovery_blended
ENC_CKPTS=$CKPTS python discover_ours.py

echo
echo "=== blended voicing, BPS (32 pieces) ==="
export DISC_OUT_DIR=results/discovery_bps_blended
ENC_CKPTS=$CKPTS python discover_ours.py $BPS_ALL32_SPACE

echo
echo "ALL DONE"
