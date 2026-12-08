#!/bin/bash
#SBATCH --job-name=eval_bps_strd
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_eval_bps_strd_%j.log
#
# Stride sweep for sliding-window discovery, PatternGraph tismir only, BPS
# only (scoped -- stride=2 already won cleanly across all 8 checkpoints on
# both datasets; this checks whether a different amount of overlap does
# better/worse before picking a final default or redoing the full sweep).
# stride=2 (results/discovery_bps_sliding/tismir) and the non-overlapping
# baseline (stride=5, results/discovery_bps/tismir) already exist -- this
# adds stride=1 (max overlap, 4/5 notes shared between consecutive windows),
# stride=3, and stride=4 (mild overlap, 1/5 notes shared).

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle

cd "$EVAL_ROOT/code"

BPS_ALL32_SPACE=$(python3 -c "print(' '.join(f'BPS-{i:02d}' for i in range(1,33)))")

for step in 1 3 4; do
  echo "=== tismir, BPS, stride=$step ==="
  export ENC_STEP=$step
  export DISC_OUT_DIR=results/discovery_bps_stride${step}
  ENC_CKPTS=tismir python discover_ours.py $BPS_ALL32_SPACE
done

echo "ALL DONE"
