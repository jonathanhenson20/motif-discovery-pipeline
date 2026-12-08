#!/bin/bash
#SBATCH --job-name=eval_v28_ret
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_eval_v28_retrieval_%j.log
#
# Redo of the v28 retrieval eval with the RIGHT script. The first attempt
# (submit_eval_timewin.sh, job 31436469) used compare_pattern_retrieval.py,
# which has its own different metric schema (micro/macro P/R/F1 + TP/FP/FN,
# no candidate_pool breakdown) -- it ran clean, but the output doesn't match
# what summarize_all_results.py/make_all_maps.py expect. The actual script
# that produces the "candidate_pool"/Exact-Note-Onset-P/R/F1 schema matching
# tismir/v25's existing results is evaluate_pattern_retrieval.py (confirmed
# via label_retrieval_results.py's own comment distinguishing the two).
# Discovery from the first run is correct and NOT rerun here.
#
# Writes to the SAME output dir as the first attempt (results/retrieval/
# patterngraph_v28), overwriting its wrong-schema retrieval_metrics.json
# with the right one.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle

cd "$EVAL_ROOT"

python code/evaluate_pattern_retrieval.py \
    --checkpoint checkpoints/v28/backbone_finetuned.ckpt \
    --cfg checkpoints/tismir/config.yaml \
    --output_dir results/retrieval/patterngraph_v28
