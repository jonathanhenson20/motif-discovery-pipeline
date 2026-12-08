#!/bin/bash
#SBATCH --job-name=smoke_poly
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:30:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_smoke_poly_%j.log
#
# Validates BOTH mentor-directed pipeline changes end to end:
#
# 1) 2026-10-25 "keep all tracks": pattern_to_data's per-note part support,
#    _measure_notes/extract_windows/extract_note_windows/extract_time_
#    windows's core_parts tracking, and ContrastiveGraphDataset.__getitem__'s
#    anchor_parts/pos_parts wiring. Checks BOTH that keep_all_voices=False
#    (default) is a pure regression -- identical behavior to before this
#    change -- AND that keep_all_voices=True actually produces multi-voice
#    graphs (anchor.part with >1 distinct value) on the datasets confirmed
#    genuinely polyphonic in their raw form (bachchorales/barbershop/cmad/
#    pop909_official_train/urmp), while staying a no-op on the single-part
#    ones (bimmuda/cocopops/essen/melodyhub).
#
# 2) 2026-10-26 "diatonic-only": revived pa_tt/di (sp_pt/ci's diatonic
#    substitutes, off-scale-gated same as the original pre-v27 design) plus
#    scale-snapping for elaboration/contour_scale/imeta_contour/imeta_rhythm/
#    the pitch jitter layer, and window-level dropping of windows with no
#    detected key signature. Checks that diatonic_only=True correctly
#    excludes all no-key windows (dataset-level), and directly/in-isolation
#    verifies each transform's own specific in-scale guarantee with
#    synthetic diatonic/chromatic patterns (function-level, not inferred
#    through the full dataset pipeline -- see test_diatonic_transform_
#    functions()'s docstring for why that distinction matters).
#
# Pure CPU, no checkpoint, but imports torch/torch_geometric/ramodel -- must
# run via sbatch, not directly on the login node.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=1

cd /home/jhenson3/contrastive
python3 smoke_test_dataset.py
