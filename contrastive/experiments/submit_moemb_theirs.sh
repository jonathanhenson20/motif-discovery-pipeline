#!/bin/bash
#SBATCH --job-name=moemb_theirs
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_moemb_theirs_%j.log
#
# Full 26-piece MoEmb baseline run, now scoring BOTH our own discovery
# method (Otsu-cut clustering) AND a reimplementation of MoEmb's own
# published motif-grouping step (find_motives_sim, swept over threshold
# on our 26 pieces -- see their_discovery()'s docstring in baseline_moemb.py
# for why their CV-based threshold selection isn't replicated directly).
#
# This job loads three real MoEmb-stage checkpoints (MNID, boundary,
# contrastive/MoEmb embedding) and runs forward passes -- per the hardened
# no-exceptions rule (2026-08-31), this MUST go through sbatch, not be
# backgrounded directly on the login node.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate

cd ~/transformations/pitch_transformations
python -u baseline_moemb.py
