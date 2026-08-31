#!/bin/bash
#SBATCH --job-name=cl_40songs_1bar_v13
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_40songs_1bar_v13_%j.log
#
# v13: same recipe as v12 (backbone-lr-scale 0.3, no-proj-head, hard
# negatives, chunk-bars 1, 40 songs/dataset, 25 epochs) plus three fixes
# from the v12-vs-pretrained_dpitch cos-summary comparison:
#
#   - --register-jitter-semitones 4 (NEW flag, off by default -- see
#     dataset.py's ContrastiveGraphDataset.__getitem__): a shared +-4
#     semitone shift applied to BOTH anchor and positive, on top of
#     whichever named transform ran. Motivated by pa_tt/di showing the same
#     offscale-chromaticism gate but opposite outcomes after v12 fine-tuning
#     (di improved at every window size, pa_tt got WORSE specifically at
#     1-bar -- v12's own trained scale) -- consistent with the fine-tuned
#     encoder leaning on absolute pitch register as an easy InfoNCE
#     shortcut (plausible given dpitch pretraining doesn't reliably encode
#     RELATIVE pitch either, confirmed earlier). Since the shift is shared
#     between anchor and positive it cancels out of their relative
#     relationship -- whatever a named transform (pa_tt included) teaches is
#     unchanged; only the pair's absolute register floats, window to window.
#     Purely additive (sp_pt's mechanism), never the lossy scale-degree
#     quantization pa_tt/di use, so it composes safely with every transform.
#   - Epoch-salted transform-draw + jitter seeds (ALWAYS ON, not a flag --
#     pure bug fix): previously __getitem__'s seed was a fixed function of
#     window index alone, so every window got the exact same named-transform
#     pairing on every single epoch for the whole run, never resampled.
#     set_epoch() is now called each epoch via _SetEpochCallback.
#   - FR_MIN_NOTES_ABS 3->2 + fr_single guaranteed-floor fallback
#     (combined_transforms.py, ALWAYS ON): measured on the real 40-song
#     training pool, fr_single's success rate was only 25.3% (worst of all
#     19 transforms, corpus median window is 4 notes) because it had no
#     fallback once its one candidate fragment size undershot the floor;
#     now 91.8%. fr_seq/fr_trunc_head/fr_trunc_tail also rose (49.9%/57.8%/
#     57.8% -> 71.1%/76.2%/76.2%) from the floor change alone.
#
# Companion run: submit_contrastive_40songs_1bar_v13_nohardneg.sh -- same
# recipe minus --hard-negatives, to separately attribute effects. This run
# (register jitter + hard negatives together) targets the pa_tt/register
# story; the nohardneg companion targets the r/pr retrograde regression,
# hypothesized to come from HardNegativeBatchSampler's stat vector
# (n_notes/pitch_mean/note_density/dur_mean -- no shape/contour terms) being
# unable to distinguish a window from its own retrograde, since reversing
# note order leaves all four of those stats unchanged.

module load gcc
source ~/RAModel/.venv/bin/activate
mkdir -p ~/contrastive/runs/40songs_1bar_v13
python ~/contrastive/train_contrastive.py \
    --out-dir ~/contrastive/runs/40songs_1bar_v13 \
    --epochs 25 \
    --batch-size 128 \
    --num-workers 4 \
    --max-songs-per-dataset 40 \
    --chunk-bars 1 \
    --backbone-lr-scale 0.3 \
    --no-proj-head \
    --hard-negatives \
    --register-jitter-semitones 4
