#!/bin/bash
#SBATCH --job-name=cl_poly_dia_md
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_poly_dia_md_%j.log
#
# 2026-10-27: same recipe as poly_diatonic (job 31489137 -- keep-all-voices +
# diatonic-only on the 5 confirmed-polyphonic datasets), but addressing the
# dataset-pool-shrink confound by actually using more of each polyphonic
# dataset instead of the uniform 40-song cap. Real song counts available:
# bachchorales 53, barbershop 44, cmad 22 (hard ceiling -- that's all there
# is), pop909_official_train 809, urmp 44. --max-songs-per-dataset 1000
# effectively removes the cap for the 4 small sets (they saturate at their
# true sizes: 53/44/22/44 = 163 total), and --max-songs-override caps pop909
# specifically at 150 (not its full 809, which would make it ~48% of the
# pool and swamp the balance the original 9-dataset recipe had) -- total
# pool 163+150=313 songs, vs. 182 for the original uniform-40-cap run and
# 360 for weighted_padcrop's 9-dataset pool. Complements (not a replacement
# for) submit_contrastive_allvoices_9ds.sh's cleaner all-9-dataset ablation
# -- this one stays true to the mentor's literal "only polyphonic datasets"
# instruction while giving it more data to work with.

set -euo pipefail
module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
export PYTHONUNBUFFERED=1

OUT=~/contrastive/runs/40songs_poly_diatonic_moredata
mkdir -p "$OUT"

python ~/contrastive/train_contrastive.py \
    --out-dir "$OUT" \
    --epochs 25 --batch-size 128 --num-workers 4 \
    --max-songs-per-dataset 1000 \
    --max-songs-override "pop909_official_train=150" \
    --backbone-lr-scale 0.3 --hard-negatives --pool attention \
    --window-unit notes --n-notes-weighted \
    --note-pad-fraction 0.5 --note-pad-mode transform_crop \
    --datasets polyphonic --keep-all-voices --diatonic-only \
    --save-every-n-epochs 5
