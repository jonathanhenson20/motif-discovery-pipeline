#!/bin/bash
#SBATCH --job-name=cl_40songs_1bar_v14
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_40songs_1bar_v14_%j.log
#
# v14: v12's exact recipe (backbone-lr-scale 0.3, no-proj-head, hard
# negatives, chunk-bars 1, 40 songs/dataset, 25 epochs) -- command line is
# IDENTICAL to submit_contrastive_40songs_1bar_v12.sh, no new flags. Only
# what changed is what dataset.py now does unconditionally vs. what it did
# when v12 ran:
#
#   - Epoch-salted transform-draw seeds (ALWAYS ON, pure bug fix -- see
#     ContrastiveGraphDataset.set_epoch's docstring): v12 was trained with a
#     seed that was a fixed function of window index alone, so every window
#     got the exact same named-transform pairing on every epoch for the
#     whole run, never resampled. Now genuinely resampled each epoch.
#   - FR_MIN_NOTES_ABS 3->2 + fr_single guaranteed-floor fallback
#     (combined_transforms.py, ALWAYS ON): fr_single 25%->92% success on the
#     real training pool, fr_seq/fr_trunc_head/fr_trunc_tail also up.
#
# Deliberately does NOT pass --register-jitter-semitones (v13's third
# change, tested separately in 40songs_1bar_v13). Dropped after v13 showed
# it made pa_tt WORSE when isolated (v12->v13, hard-negatives held constant:
# 0.369->0.333 centered cosine sim, backwards from what it was meant to
# fix) and v13's pattern-map clustering looked visibly more fragmented than
# v12's on real pieces (urpattern_v9style comparison, Bach-CelloSuite1-
# 3Courante). Hard negatives kept ON: v13_nohardneg's better pa_tt/pr
# cosine-similarity numbers were called into question by its own t-SNE
# reorganizing cleanly by surface stats (n_notes/pitch_mean -- exactly the
# shortcut hard-negative mining exists to prevent) AND by its pattern-map
# output looking even MORE fragmented than v13's, not less -- two signals
# against nohardneg's apparent cosine-similarity win, so hard negatives
# stay on here rather than being dropped again.
#
# So v14 isolates: keep the two changes that look like real fixes (epoch
# resampling, fragmentation floor), drop the one that looks like it hurt
# (register jitter), keep hard negatives (the removal experiment didn't
# hold up under closer inspection).

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/40songs_1bar_v14
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/40songs_1bar_v14 \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.3 \
    --no-proj-head \
    --hard-negatives
