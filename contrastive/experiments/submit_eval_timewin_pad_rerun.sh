#!/bin/bash
#SBATCH --job-name=eval_tw_pad2
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_eval_tw_pad2_%j.log
#
# Rerun of timewin_padreal/timewin_padcrop discovery+retrieval after fixing
# extract_time_windows()'s dead pad_fraction parameter (dataset.py:1039 was
# hardcoding the pad-notes list to [] regardless of note_pad_mode/
# pad_fraction -- confirmed by the two retrained checkpoints now having
# different md5sums, where before the fix they were byte-identical).
# timewin_weighted/timewin_relevant never used padding and are unaffected --
# their results from submit_eval_timewin_ablations.sh still stand.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle

cd "$EVAL_ROOT/code"

echo "=== discovery ==="
ENC_CKPTS=timewin_padreal,timewin_padcrop python discover_ours.py

for name in timewin_padreal timewin_padcrop; do
  echo "=== retrieval: $name ==="
  python evaluate_pattern_retrieval.py \
      --checkpoint "/home/jhenson3/contrastive/runs/40songs_${name}/backbone_finetuned.ckpt" \
      --cfg "$EVAL_ROOT/checkpoints/tismir/config.yaml" \
      --output_dir "results/retrieval/patterngraph_${name}"
done
