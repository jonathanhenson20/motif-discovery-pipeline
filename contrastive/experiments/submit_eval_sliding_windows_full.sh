#!/bin/bash
#SBATCH --job-name=eval_slide_full
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_eval_slide_full_%j.log
#
# Full sliding-window (stride=2 on 5-note windows, 3 of 5 notes overlap
# between consecutive windows) discovery rerun, for every PatternGraph
# checkpoint that appears in all_results_summary.csv or
# polyphonic_diatonic_ablation_results.csv, on BOTH the 26-piece URPattern
# set and BPS (32 pieces) -- confirmed scoped test (tismir/v28, BPS only)
# showed a real Occ-F gain (0.300->0.325, 0.301->0.314) vs. the default
# non-overlapping tiling, unlike whole-piece encoding which made things
# worse on the same two checkpoints.
#
# Scope note: this ONLY covers discover_ours.py (PatternGraph's own
# discovery) -- M2BERT's windowing (baseline_m2bert.py) is a separate,
# hardcoded non-overlapping chunker with no stride parameter (would need
# its own code change, not done here), and MoEmb doesn't window at all (its
# own trained boundary-detection model produces spans directly). Retrieval
# is NOT rerun here either -- its own --candidate-stride already defaults
# to 1 (every distinct onset), i.e. already maximally dense/"sliding" by
# default; there's no non-overlapping retrieval baseline to redo.
#
# Checkpoints: tismir, v25, v28, weighted_padcrop, relevant_padcrop (the 5
# in bps_round1_results.csv / all_results_summary.csv) + poly_diatonic,
# allvoices, poly_diatonic_moredata (the 3 in polyphonic_diatonic_ablation_
# results.csv) -- all 8 already registered in encoding_context_compare.py's
# _KNOWN dict, so ENC_CKPTS can select all of them in one discover_ours.py
# call per piece-set.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle
export ENC_STEP=2

cd "$EVAL_ROOT/code"

CKPTS="tismir,v25,v28,weighted_padcrop,relevant_padcrop,poly_diatonic,allvoices,poly_diatonic_moredata"
BPS_ALL32_SPACE=$(python3 -c "print(' '.join(f'BPS-{i:02d}' for i in range(1,33)))")

echo "=== sliding windows, 26-piece URPattern set ==="
export DISC_OUT_DIR=results/discovery_sliding
ENC_CKPTS=$CKPTS python discover_ours.py

echo
echo "=== sliding windows, BPS (32 pieces) ==="
export DISC_OUT_DIR=results/discovery_bps_sliding
ENC_CKPTS=$CKPTS python discover_ours.py $BPS_ALL32_SPACE

echo
echo "ALL DONE"
