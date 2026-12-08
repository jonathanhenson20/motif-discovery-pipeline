#!/bin/bash
#SBATCH --job-name=eval_round2
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_eval_round2_%j.log
#
# Discovery + retrieval for all 4 of the 2026-10-13 follow-up checkpoints
# (notewin_v2, timewin_v2, pad1beat, pad1bar), run together once their
# training jobs finish -- submitted with --dependency=afterok so this sits
# queued and starts automatically, no need to babysit and resubmit by hand.
# Registry already updated (encoding_context_compare.py, both copies) to
# point directly at ~/contrastive/runs/40songs_<name>/backbone_finetuned.ckpt
# -- no copy-into-bundle step, so no race condition with the dependency.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle

cd "$EVAL_ROOT"

echo "=== discovery (all 4 checkpoints) ==="
ENC_CKPTS=notewin_v2,timewin_v2,pad1beat,pad1bar python code/discover_ours.py

echo "=== retrieval: notewin_v2 ==="
python code/evaluate_pattern_retrieval.py \
    --checkpoint /home/jhenson3/contrastive/runs/40songs_notewin_v2/backbone_finetuned.ckpt \
    --cfg checkpoints/tismir/config.yaml \
    --output_dir results/retrieval/patterngraph_notewin_v2

echo "=== retrieval: timewin_v2 ==="
python code/evaluate_pattern_retrieval.py \
    --checkpoint /home/jhenson3/contrastive/runs/40songs_timewin_v2/backbone_finetuned.ckpt \
    --cfg checkpoints/tismir/config.yaml \
    --output_dir results/retrieval/patterngraph_timewin_v2

echo "=== retrieval: pad1beat ==="
python code/evaluate_pattern_retrieval.py \
    --checkpoint /home/jhenson3/contrastive/runs/40songs_pad1beat/backbone_finetuned.ckpt \
    --cfg checkpoints/tismir/config.yaml \
    --output_dir results/retrieval/patterngraph_pad1beat

echo "=== retrieval: pad1bar ==="
python code/evaluate_pattern_retrieval.py \
    --checkpoint /home/jhenson3/contrastive/runs/40songs_pad1bar/backbone_finetuned.ckpt \
    --cfg checkpoints/tismir/config.yaml \
    --output_dir results/retrieval/patterngraph_pad1bar
