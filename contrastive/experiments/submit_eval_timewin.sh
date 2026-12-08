#!/bin/bash
#SBATCH --job-name=eval_timewin
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_eval_timewin_%j.log
#
# Retrieval + discovery eval for the new "timewin" checkpoint
# (~/contrastive/runs/40songs_timewin/backbone_finetuned.ckpt, variable
# time-span windows 1 beat .. 2 bars) against the 26-piece qualifying set.
# Runs the local_eval_bundle's own scripts (discover_ours.py,
# compare_pattern_retrieval.py) directly on the cluster instead of the
# laptop -- EVAL_ROOT points at the scratch bundle, which already has
# checkpoints/timewin/backbone_finetuned.ckpt (copied there) and
# encoding_context_compare.py's "timewin" entry (registered there) from
# this session. Verified before writing this script: ~/RAModel/.venv
# already has every package these scripts need (mir_eval, music21,
# pretty_midi, sklearn, miditoolkit, torch_geometric), and ~/RAModel is on
# the required ismir2026 branch -- no separate eval_venv setup needed.
#
# Retrieval runs FIRST (stated priority); discovery second. Both write into
# the bundle's own results/ dir, matching what make_all_maps.py and
# summarize_all_results.py (already updated with "PatternGraph time-windows"
# rows) expect to find.
#
# OMP/MKL pinned to 1 thread: neither script calls torch.set_num_threads()
# itself, and this cluster has a documented 2650x slowdown from PyTorch
# defaulting to one thread per visible core on tiny-graph workloads like
# these (see train_contrastive.py's --num-threads comment) -- cheap
# insurance against the same trap here.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle

# cwd is the BUNDLE ROOT, not code/ -- both scripts default their output
# paths to a RELATIVE "results/..." (see make_all_maps.py's own docstring:
# "reads .\results, writes .\maps", implying cwd is the directory results/
# and maps/ are siblings of, i.e. bundle root where checkpoints/ and code/
# also live). Running from inside code/ instead would scatter output under
# code/results/ instead, where make_all_maps.py/summarize_all_results.py
# (which also default to "results" relative to THEIR cwd) would never see
# it. No prior results exist yet on this scratch bundle to verify against
# (all prior tismir/v25 runs happened on the laptop's own bundle copy), so
# this is a fresh, deliberately-matched convention, not a confirmed one --
# check on the first run's printed output paths before trusting it blindly.
cd "$EVAL_ROOT"

echo "=== retrieval (PatternGraph, timewin checkpoint) ==="
python code/compare_pattern_retrieval.py \
    --checkpoint checkpoints/timewin/backbone_finetuned.ckpt \
    --cfg checkpoints/tismir/config.yaml \
    --output_dir results/retrieval/patterngraph_timewin

echo "=== discovery (timewin checkpoint only -- tismir/v25 already done) ==="
ENC_CKPTS=timewin python code/discover_ours.py
