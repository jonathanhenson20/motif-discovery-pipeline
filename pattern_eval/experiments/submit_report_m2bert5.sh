#!/bin/bash
#SBATCH --job-name=rep_m2b5
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-5
#SBATCH --output=/scratch/jhenson3/analysis_out/pattern_recognition/report_2026_12/slurm_m2b5_%A_%a.log
#
# Mentor status report (2026-12-08): M2BERT DISCOVERY with 5-note windows, the
# same window size as PatternGraph. Every M2BERT discovery row in
# rl_h10v10_results.csv used M2B_NOTES's 1-note default (Occ-F = 0 by
# construction); the only 5-note runs were on the OLD BPS data.
#   task = dataset x checkpoint   0-2 URPattern-26   3-5 BPS-32 (cleaned)
#   checkpoint: frozen | CL default (runs_m2bert) | CL timewin (runs_m2bert_timewin)
set -euo pipefail
i=$SLURM_ARRAY_TASK_ID
d=$((i / 3)); c=$((i % 3))
CK=(/scratch/jhenson3/baselines/m2bert_ckpt/model_best.ckpt
    /home/jhenson3/contrastive/runs_m2bert/backbone_finetuned.ckpt
    /home/jhenson3/contrastive/runs_m2bert_timewin/backbone_finetuned.ckpt)
NM=(frozen cl timewin)
module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 M2B_NUM_THREADS=8 PYTHONUNBUFFERED=1
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle
export URPATTERN_BASE="$EVAL_ROOT/dataset/URPattern-Dataset/Annotated"
export M2B_CKPT=${CK[$c]} M2B_NOTES=5 M2B_LABEL=m2bert_${NM[$c]}_5note
cd "$EVAL_ROOT/code"
if [ $d = 0 ]; then
  export M2B_OUT_DIR="$EVAL_ROOT/code/results/discovery_5note/m2bert_${NM[$c]}"
  mkdir -p "$M2B_OUT_DIR"; python baseline_m2bert.py
else
  export M2B_OUT_DIR="$EVAL_ROOT/code/results/discovery_bps_5note_clean/m2bert_${NM[$c]}"
  mkdir -p "$M2B_OUT_DIR"
  python baseline_m2bert.py $(python3 -c "print(' '.join(f'BPS-{i:02d}' for i in range(1,33)))")
fi
echo ALL DONE
