#!/bin/bash
#SBATCH --job-name=eval_bps_r2
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_eval_bps_r2_%j.log
#
# Follow-up to submit_eval_bps.sh/submit_eval_bps_baselines.sh, covering four
# gaps found while reviewing the first round of BPS results:
#
# 1. M2BERT after CL was SKIPPED in round 1 ("checkpoint only exists on the
#    laptop") -- it's since been uploaded: ~/contrastive/runs_m2bert/
#    backbone_finetuned.ckpt (Oct 25), confirmed in the {"state_dict": ...}
#    format build_model() expects. Run here with M2B_NOTES=5, matching the
#    frozen-5note rerun already queued in submit_render_bps_maps.sh (job
#    31489392) -- apples-to-apples window size, not the 1-note default.
#
# 2. --isolated (single-pattern) retrieval was never run for ANY BPS method
#    in round 1 -- everything so far is shared-budget only. Added for every
#    PatternGraph checkpoint, M2BERT frozen/CL, and MoEmb frozen/CL (fold-0).
#
# 3. --overlap-threshold (default 0.5, gates ONLY micro_f1/macro_f1 -- see
#    retrieval_metrics.py's span_jaccard check, NOT exact_f1/note_f1/onset_f1
#    which use best-jaccard greedy matching unconditionally) is a much
#    harsher bar for BPS's short 4-9-note motifs than for URPattern's longer
#    ones: a 1-2 note error on a 4-note span swings Jaccard far more than the
#    same absolute error on a 10-note span. Added a 0.3 variant for tismir
#    and m2bert_frozen (isolated) to show the sensitivity directly, instead
#    of guessing a single "correct" replacement value.
#
# 4. Discovery clustering has always called auto_threshold (Otsu) directly,
#    unconditionally, in all three scripts (ours/M2BERT/MoEmb) --
#    silhouette_threshold existed but was never wired in anywhere, despite
#    its own docstring describing exactly the failure mode suspected here
#    (Otsu collapsing a piece with several genuinely distinct motifs into
#    too few clusters -- BPS pieces can have 8 distinct motif types, far
#    more than typical URPattern pieces). Added urpattern_eval.pick_threshold()
#    this session, switched by DISCOVERY_THRESHOLD_FN=silhouette (default
#    "auto" reproduces every prior run exactly) -- reran discovery for
#    tismir/v28/m2bert_frozen(5note)/m2bert_cl(5note) with it, separate
#    output dirs so the Otsu numbers aren't overwritten.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle

cd "$EVAL_ROOT/code"

BPS_ALL32=$(python3 -c "print(','.join(f'BPS-{i:02d}' for i in range(1,33)))")
BPS_ALL32_SPACE=$(python3 -c "print(' '.join(f'BPS-{i:02d}' for i in range(1,33)))")
BPS_FOLD0=$(python3 -c "print(','.join(f'BPS-{i:02d}' for i in range(1,8)))")
BPS_FOLD0_SPACE=$(python3 -c "print(' '.join(f'BPS-{i:02d}' for i in range(1,8)))")
CFG="$EVAL_ROOT/checkpoints/tismir/config.yaml"

# ---------------------------------------------------------------- 1. M2BERT after CL
echo "=== M2BERT after CL, discovery (BPS, 32 pieces, 5-note windows) ==="
export URPATTERN_BASE="$EVAL_ROOT/dataset/URPattern-Dataset/Annotated"
export M2B_CKPT=/home/jhenson3/contrastive/runs_m2bert/backbone_finetuned.ckpt
export M2B_NOTES=5
export M2B_OUT_DIR="$EVAL_ROOT/code/results/discovery_bps_5note/m2bert_cl"
export M2B_LABEL=m2bert_cl_5note
mkdir -p "$M2B_OUT_DIR"
python baseline_m2bert.py $BPS_ALL32_SPACE
unset M2B_NOTES

echo
echo "=== M2BERT after CL, retrieval shared-budget (BPS, 32 pieces) ==="
python compare_pattern_retrieval_baselines.py --encoder m2bert \
    --checkpoint "$M2B_CKPT" \
    --pieces "$BPS_ALL32" \
    --output_dir results/retrieval/bps_m2bert_cl

echo
echo "=== M2BERT after CL, retrieval isolated (BPS, 32 pieces) ==="
python compare_pattern_retrieval_baselines.py --encoder m2bert \
    --checkpoint "$M2B_CKPT" \
    --pieces "$BPS_ALL32" \
    --isolated \
    --output_dir results/retrieval/bps_m2bert_cl_isolated

# ---------------------------------------------------------- 2. isolated retrieval
declare -A PG_CKPT=(
  [tismir]="$EVAL_ROOT/checkpoints/tismir/epoch37-step357826-val_loss3.4517.ckpt"
  [v25]="$EVAL_ROOT/checkpoints/v25/backbone_finetuned.ckpt"
  [v28]="$EVAL_ROOT/checkpoints/v28/backbone_finetuned.ckpt"
  [weighted_padcrop]="/home/jhenson3/contrastive/runs/40songs_weighted_padcrop/backbone_finetuned.ckpt"
  [relevant_padcrop]="/home/jhenson3/contrastive/runs/40songs_relevant_padcrop/backbone_finetuned.ckpt"
)
for name in tismir v25 v28 weighted_padcrop relevant_padcrop; do
  echo
  echo "=== PatternGraph $name, retrieval isolated (BPS, 32 pieces) ==="
  python evaluate_pattern_retrieval.py \
      --checkpoint "${PG_CKPT[$name]}" \
      --cfg "$CFG" \
      --pieces "$BPS_ALL32" \
      --isolated \
      --output_dir "results/retrieval/bps_patterngraph_${name}_isolated"
done

echo
echo "=== M2BERT frozen, retrieval isolated (BPS, 32 pieces) ==="
python compare_pattern_retrieval_baselines.py --encoder m2bert \
    --pieces "$BPS_ALL32" \
    --isolated \
    --output_dir results/retrieval/bps_m2bert_frozen_isolated

echo
echo "=== MoEmb frozen, retrieval isolated (BPS, fold-0 held-out 7 pieces ONLY) ==="
export MOEMB_TMP_DIR=/scratch/jhenson3/moemb_bps_csv_tmp
python compare_pattern_retrieval_baselines.py --encoder moemb \
    --pieces "$BPS_FOLD0" \
    --moemb-tmp-dir "$MOEMB_TMP_DIR" \
    --isolated \
    --output_dir results/retrieval/bps_moemb_fold0_isolated

echo
echo "=== MoEmb after CL, retrieval isolated (BPS, fold-0 held-out 7 pieces ONLY) ==="
# --moemb-finetuned-backbone (NOT --checkpoint, which for moemb means the
# embedding-head contrast_0.ckpt) -- our fine-tuning only ever touches the
# MidiModernBERT backbone, loaded on top of the frozen embedding head.
python compare_pattern_retrieval_baselines.py --encoder moemb \
    --moemb-finetuned-backbone /home/jhenson3/contrastive/runs_moemb/40songs_cl/backbone_finetuned.ckpt \
    --pieces "$BPS_FOLD0" \
    --moemb-tmp-dir "$MOEMB_TMP_DIR" \
    --isolated \
    --output_dir results/retrieval/bps_moemb_cl_fold0_isolated

# ------------------------------------------------- 3. overlap-threshold sensitivity
echo
echo "=== PatternGraph tismir, retrieval isolated, overlap-threshold=0.3 (BPS) ==="
python evaluate_pattern_retrieval.py \
    --checkpoint "${PG_CKPT[tismir]}" \
    --cfg "$CFG" \
    --pieces "$BPS_ALL32" \
    --isolated \
    --overlap-threshold 0.3 \
    --output_dir results/retrieval/bps_patterngraph_tismir_isolated_thr03

echo
echo "=== M2BERT frozen, retrieval isolated, overlap-threshold=0.3 (BPS) ==="
python compare_pattern_retrieval_baselines.py --encoder m2bert \
    --pieces "$BPS_ALL32" \
    --isolated \
    --overlap-threshold 0.3 \
    --output_dir results/retrieval/bps_m2bert_frozen_isolated_thr03

# -------------------------------------------------- 4. silhouette discovery rerun
echo
echo "=== discovery, silhouette_threshold instead of Otsu (BPS, tismir+v28) ==="
export DISCOVERY_THRESHOLD_FN=silhouette
export DISC_OUT_DIR=results/discovery_bps_silhouette
ENC_CKPTS=tismir,v28 python discover_ours.py $BPS_ALL32_SPACE

echo
echo "=== M2BERT frozen, discovery, silhouette_threshold (BPS, 5-note windows) ==="
unset M2B_CKPT
export M2B_NOTES=5
export M2B_OUT_DIR="$EVAL_ROOT/code/results/discovery_bps_silhouette/m2bert_frozen_5note"
export M2B_LABEL=m2bert_frozen_5note_silhouette
mkdir -p "$M2B_OUT_DIR"
python baseline_m2bert.py $BPS_ALL32_SPACE

echo
echo "=== M2BERT after CL, discovery, silhouette_threshold (BPS, 5-note windows) ==="
export M2B_CKPT=/home/jhenson3/contrastive/runs_m2bert/backbone_finetuned.ckpt
export M2B_OUT_DIR="$EVAL_ROOT/code/results/discovery_bps_silhouette/m2bert_cl_5note"
export M2B_LABEL=m2bert_cl_5note_silhouette
mkdir -p "$M2B_OUT_DIR"
python baseline_m2bert.py $BPS_ALL32_SPACE
unset DISCOVERY_THRESHOLD_FN M2B_NOTES

# -------------------------------------------------------------- 5. updated maps
# Re-render the BPS discovery maps (originally job 31489392, which crashed
# on this exact step: it ran `cd "$EVAL_ROOT"` then referenced relative
# "results/..." paths, but every results/ dir actually lives under
# code/results/, not bundle-root results/ -- confirmed by every other
# results-producing call in this file, which all `cd "$EVAL_ROOT/code"`
# first. Fixed here: stay in code/, output under code/maps/ instead).
echo
echo "=== re-rendering BPS discovery maps with M2BERT-after-CL added ==="
cd "$EVAL_ROOT/code"
python render_pattern_maps.py discovery \
    --out-dir maps/discovery_bps \
    --methods \
      "MoEmb (frozen)=results/discovery_bps_fold0/moemb/discovery_patterns.json" \
      "MoEmb (after CL)=results/discovery_bps_fold0/moemb_cl/discovery_patterns.json" \
      "PatternGraph tismir=results/discovery_bps/tismir/discovery_patterns.json" \
      "PatternGraph v28=results/discovery_bps/v28/discovery_patterns.json" \
      "M2BERT frozen=results/discovery_bps/m2bert_frozen/discovery_patterns.json" \
      "M2BERT frozen (5-note)=results/discovery_bps_5note/m2bert_frozen/discovery_patterns.json" \
      "M2BERT after CL (5-note)=results/discovery_bps_5note/m2bert_cl/discovery_patterns.json"

echo
echo "ALL DONE"
