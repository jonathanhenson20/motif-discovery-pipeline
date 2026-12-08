#!/bin/bash
#SBATCH --job-name=eval_bps_sweep
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_eval_bps_sweep_%j.log
#
# Overlap-threshold sweep for PatternGraph tismir, isolated retrieval, on
# BPS -- 0.5 vs 0.3 alone showed Hard-F1 jumping ~32% relative, which could
# mean 0.5 is just too harsh for BPS's short motifs, or could mean we're
# picking up near-miss garbage as the bar drops. A full sweep shows the
# actual precision/recall tradeoff curve instead of trusting two points.
# NOTE: this only matters for Hard -- Exact/Note/Onset don't use
# --overlap-threshold at all (see metrics_equations.tex), so for BPS it may
# be simpler to just lean on those three as the primary comparison instead
# of chasing a single "right" cutoff for Hard.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle

cd "$EVAL_ROOT/code"

BPS_ALL32=$(python3 -c "print(','.join(f'BPS-{i:02d}' for i in range(1,33)))")
CFG="$EVAL_ROOT/checkpoints/tismir/config.yaml"
CKPT="$EVAL_ROOT/checkpoints/tismir/epoch37-step357826-val_loss3.4517.ckpt"

for thr in 0.1 0.2 0.4 0.6 0.7; do
  echo "=== tismir isolated, overlap-threshold=$thr ==="
  python evaluate_pattern_retrieval.py \
      --checkpoint "$CKPT" \
      --cfg "$CFG" \
      --pieces "$BPS_ALL32" \
      --isolated \
      --overlap-threshold "$thr" \
      --output_dir "results/retrieval/bps_patterngraph_tismir_isolated_thr$(echo $thr | tr -d '.')"
done
# 0.3 and 0.5 already exist (results/retrieval/bps_patterngraph_tismir_isolated{,_thr03})

echo "ALL DONE"
