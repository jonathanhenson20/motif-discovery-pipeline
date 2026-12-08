#!/bin/bash
#SBATCH --job-name=bps_redo
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=16:00:00
#SBATCH --array=0-10
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_bps_redo_%A_%a.log
#
# 2026-12-01: rerun EVERY BPS result in the eval bundle that was still computed
# on the OLD BPS data (MoEmb's motif-notes-only copy, before hyu56's fixed
# upload was installed on 11/17). Found by checking each folder: retrieval
# summary.csv n_reference_notes=44005 (old) vs 36924 (new), fold-0
# n_reference=1294 (old) vs 1323 (new), and discovery files dated before 11/17.
#
# Each task first MOVES its own old output folders to $BK (nothing deleted),
# then writes fresh results under the ORIGINAL folder names, so every
# existing CSV/render script picks up the new numbers unchanged.
#
#   0  tismir            discovery_bps + retrieval shared/isolated
#                        + isolated overlap-threshold sweep 0.1-0.7
#   1  v25               discovery_bps + retrieval shared/isolated
#   2  v28               "
#   3  weighted_padcrop  "
#   4  relevant_padcrop  "
#   5  weighted_padcrop_wholepiece_fast  discovery (per-window + matched
#                        whole-piece) + retrieval shared/isolated
#   6  weighted_padcrop_wholepiece_v2    "
#   7  baselines         MoEmb fold-0 isolated (frozen, after CL), M2BERT
#                        frozen isolated (+thr 0.3), M2BERT after CL shared/
#                        isolated, M2BERT 5-note discovery (frozen, after CL)
#   8  ablations A       stride 1/3/4 (tismir), whole-piece encoding
#                        (tismir, v28), silhouette threshold (tismir, v28,
#                        M2BERT frozen/CL 5-note)
#   9  ablations B       sliding windows (step 2), 8 checkpoints
#   10 ablations C       blended voicing, 4 checkpoints
#
# Already on the new data, NOT touched here: all rl_h10v10* runs, MoEmb/M2BERT
# timewin + allvoices, discovery_bps/{m2bert_frozen,moemb_*}, discovery_bps_fold0,
# retrieval/bps_moemb_fold0 + bps_moemb_cl_fold0 (shared).
# Spectral BPS (11/03) is separate: submit_spectral_v2.sh --array=4-7.

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle
export URPATTERN_BASE="$EVAL_ROOT/dataset/URPattern-Dataset/Annotated"
export MOEMB_TMP_DIR=/scratch/jhenson3/moemb_bps_csv_tmp
BK=/gpfs/fs2/scratch/jhenson3/bps_olddata_results_backup_20261201
mkdir -p "$BK"

cd "$EVAL_ROOT/code"

BPS_ALL32=$(python3 -c "print(','.join(f'BPS-{i:02d}' for i in range(1,33)))")
BPS_ALL32_SPACE=$(python3 -c "print(' '.join(f'BPS-{i:02d}' for i in range(1,33)))")
BPS_FOLD0=$(python3 -c "print(','.join(f'BPS-{i:02d}' for i in range(1,8)))")
BPS_FOLD0_SPACE=$(python3 -c "print(' '.join(f'BPS-{i:02d}' for i in range(1,8)))")
CFG="$EVAL_ROOT/checkpoints/tismir/config.yaml"
declare -A CKPT=(
  [tismir]="$EVAL_ROOT/checkpoints/tismir/epoch37-step357826-val_loss3.4517.ckpt"
  [v25]="$EVAL_ROOT/checkpoints/v25/backbone_finetuned.ckpt"
  [v28]="$EVAL_ROOT/checkpoints/v28/backbone_finetuned.ckpt"
  [weighted_padcrop]="/gpfs/fs2/scratch/jhenson3/contrastive_old_runs/40songs_weighted_padcrop/backbone_finetuned.ckpt"
  [relevant_padcrop]="/gpfs/fs2/scratch/jhenson3/contrastive_old_runs/40songs_relevant_padcrop/backbone_finetuned.ckpt"
  [weighted_padcrop_wholepiece_fast]="/gpfs/fs2/scratch/jhenson3/contrastive_old_runs/10songs_weighted_padcrop_wholepiece_fast/backbone_finetuned.ckpt"
  [weighted_padcrop_wholepiece_v2]="/gpfs/fs2/scratch/jhenson3/contrastive_old_runs/40songs_weighted_padcrop_wholepiece_v2/backbone_finetuned.ckpt"
)
M2B_FROZEN_CKPT=/scratch/jhenson3/baselines/m2bert_ckpt/model_best.ckpt
M2B_CL_CKPT=/home/jhenson3/contrastive/runs_m2bert/backbone_finetuned.ckpt
MOEMB_CL_CKPT=/home/jhenson3/contrastive/runs_moemb/40songs_cl/backbone_finetuned.ckpt

# move old result folders (paths relative to results/) out of the way
bk() {
  for d in "$@"; do
    if [ -e "results/$d" ]; then
      mkdir -p "$BK/$(dirname "$d")"
      mv "results/$d" "$BK/$d"
      echo "  backed up results/$d -> $BK/$d"
    fi
  done
}

pg_retrieval() {  # $1 = checkpoint name
  local n=$1
  echo "=== $n: retrieval shared-budget (BPS) ==="
  python evaluate_pattern_retrieval.py --checkpoint "${CKPT[$n]}" --cfg "$CFG" \
      --pieces "$BPS_ALL32" --output_dir "results/retrieval/bps_patterngraph_${n}"
  echo "=== $n: retrieval isolated (BPS) ==="
  python evaluate_pattern_retrieval.py --checkpoint "${CKPT[$n]}" --cfg "$CFG" \
      --pieces "$BPS_ALL32" --isolated --output_dir "results/retrieval/bps_patterngraph_${n}_isolated"
}

pg_discovery() {  # $1 = checkpoint name
  echo "=== $1: discovery (BPS) ==="
  DISC_OUT_DIR=results/discovery_bps ENC_CKPTS=$1 python discover_ours.py $BPS_ALL32_SPACE
}

T=$SLURM_ARRAY_TASK_ID
case $T in
  0|1|2|3|4)
    NAMES=(tismir v25 v28 weighted_padcrop relevant_padcrop)
    n=${NAMES[$T]}
    bk "discovery_bps/$n" "retrieval/bps_patterngraph_$n" "retrieval/bps_patterngraph_${n}_isolated"
    pg_discovery "$n"
    pg_retrieval "$n"
    if [ "$n" = tismir ]; then
      for thr in 0.1 0.2 0.3 0.4 0.6 0.7; do
        out="bps_patterngraph_tismir_isolated_thr$(echo $thr | tr -d '.')"
        bk "retrieval/$out"
        echo "=== tismir isolated, overlap-threshold=$thr ==="
        python evaluate_pattern_retrieval.py --checkpoint "${CKPT[tismir]}" --cfg "$CFG" \
            --pieces "$BPS_ALL32" --isolated --overlap-threshold "$thr" \
            --output_dir "results/retrieval/$out"
      done
    fi
    ;;
  5|6)
    NAMES=(weighted_padcrop_wholepiece_fast weighted_padcrop_wholepiece_v2)
    n=${NAMES[$((T-5))]}
    bk "discovery_bps/$n" "discovery_bps_wholepiece_matched/$n" \
       "retrieval/bps_patterngraph_$n" "retrieval/bps_patterngraph_${n}_isolated"
    pg_discovery "$n"
    echo "=== $n: discovery, whole-piece encoding (matched train/eval context) ==="
    ENC_ENCODINGS=whole_piece DISC_OUT_DIR=results/discovery_bps_wholepiece_matched \
        ENC_CKPTS=$n python discover_ours.py $BPS_ALL32_SPACE
    pg_retrieval "$n"
    ;;
  7)
    bk retrieval/bps_moemb_fold0_isolated retrieval/bps_moemb_cl_fold0_isolated \
       retrieval/bps_m2bert_frozen_isolated retrieval/bps_m2bert_frozen_isolated_thr03 \
       retrieval/bps_m2bert_cl retrieval/bps_m2bert_cl_isolated \
       discovery_bps_5note/m2bert_frozen discovery_bps_5note/m2bert_cl
    echo "=== MoEmb frozen, retrieval isolated (BPS-01..07) ==="
    python compare_pattern_retrieval_baselines.py --encoder moemb \
        --pieces "$BPS_FOLD0" --moemb-tmp-dir "$MOEMB_TMP_DIR" --isolated \
        --output_dir results/retrieval/bps_moemb_fold0_isolated
    echo "=== MoEmb after CL, retrieval isolated (BPS-01..07) ==="
    python compare_pattern_retrieval_baselines.py --encoder moemb \
        --moemb-finetuned-backbone "$MOEMB_CL_CKPT" \
        --pieces "$BPS_FOLD0" --moemb-tmp-dir "$MOEMB_TMP_DIR" --isolated \
        --output_dir results/retrieval/bps_moemb_cl_fold0_isolated
    echo "=== M2BERT frozen, retrieval isolated (BPS) ==="
    python compare_pattern_retrieval_baselines.py --encoder m2bert \
        --pieces "$BPS_ALL32" --isolated \
        --output_dir results/retrieval/bps_m2bert_frozen_isolated
    echo "=== M2BERT frozen, retrieval isolated, overlap-threshold=0.3 (BPS) ==="
    python compare_pattern_retrieval_baselines.py --encoder m2bert \
        --pieces "$BPS_ALL32" --isolated --overlap-threshold 0.3 \
        --output_dir results/retrieval/bps_m2bert_frozen_isolated_thr03
    echo "=== M2BERT after CL, retrieval shared-budget (BPS) ==="
    python compare_pattern_retrieval_baselines.py --encoder m2bert \
        --checkpoint "$M2B_CL_CKPT" --pieces "$BPS_ALL32" \
        --output_dir results/retrieval/bps_m2bert_cl
    echo "=== M2BERT after CL, retrieval isolated (BPS) ==="
    python compare_pattern_retrieval_baselines.py --encoder m2bert \
        --checkpoint "$M2B_CL_CKPT" --pieces "$BPS_ALL32" --isolated \
        --output_dir results/retrieval/bps_m2bert_cl_isolated
    for which in frozen cl; do
      echo "=== M2BERT $which, discovery 5-note windows (BPS) ==="
      if [ $which = frozen ]; then export M2B_CKPT=$M2B_FROZEN_CKPT; else export M2B_CKPT=$M2B_CL_CKPT; fi
      export M2B_NOTES=5
      export M2B_OUT_DIR="$EVAL_ROOT/code/results/discovery_bps_5note/m2bert_$which"
      export M2B_LABEL=m2bert_${which}_5note
      mkdir -p "$M2B_OUT_DIR"
      python baseline_m2bert.py $BPS_ALL32_SPACE
    done
    unset M2B_CKPT M2B_NOTES M2B_OUT_DIR M2B_LABEL
    ;;
  8)
    bk discovery_bps_stride1 discovery_bps_stride3 discovery_bps_stride4 \
       discovery_bps_wholepiece discovery_bps_silhouette
    for step in 1 3 4; do
      echo "=== tismir, discovery stride=$step (BPS) ==="
      ENC_STEP=$step DISC_OUT_DIR=results/discovery_bps_stride${step} \
          ENC_CKPTS=tismir python discover_ours.py $BPS_ALL32_SPACE
    done
    echo "=== tismir, v28: discovery, whole-piece encoding (BPS) ==="
    ENC_ENCODINGS=whole_piece DISC_OUT_DIR=results/discovery_bps_wholepiece \
        ENC_CKPTS=tismir,v28 python discover_ours.py $BPS_ALL32_SPACE
    echo "=== tismir, v28: discovery, silhouette threshold (BPS) ==="
    export DISCOVERY_THRESHOLD_FN=silhouette
    DISC_OUT_DIR=results/discovery_bps_silhouette \
        ENC_CKPTS=tismir,v28 python discover_ours.py $BPS_ALL32_SPACE
    for which in frozen cl; do
      echo "=== M2BERT $which, discovery 5-note, silhouette threshold (BPS) ==="
      if [ $which = frozen ]; then export M2B_CKPT=$M2B_FROZEN_CKPT; else export M2B_CKPT=$M2B_CL_CKPT; fi
      export M2B_NOTES=5
      export M2B_OUT_DIR="$EVAL_ROOT/code/results/discovery_bps_silhouette/m2bert_${which}_5note"
      export M2B_LABEL=m2bert_${which}_5note_silhouette
      mkdir -p "$M2B_OUT_DIR"
      python baseline_m2bert.py $BPS_ALL32_SPACE
    done
    unset DISCOVERY_THRESHOLD_FN M2B_CKPT M2B_NOTES M2B_OUT_DIR M2B_LABEL
    ;;
  9)
    bk discovery_bps_sliding
    echo "=== sliding windows (step 2), 8 checkpoints (BPS) ==="
    ENC_STEP=2 DISC_OUT_DIR=results/discovery_bps_sliding \
        ENC_CKPTS=tismir,v25,v28,weighted_padcrop,relevant_padcrop,poly_diatonic,allvoices,poly_diatonic_moredata \
        python discover_ours.py $BPS_ALL32_SPACE
    ;;
  10)
    bk discovery_bps_blended
    echo "=== blended voicing, 4 checkpoints (BPS) ==="
    ENC_VOICES=blended DISC_OUT_DIR=results/discovery_bps_blended \
        ENC_CKPTS=poly_diatonic,allvoices,poly_diatonic_moredata,weighted_padcrop \
        python discover_ours.py $BPS_ALL32_SPACE
    ;;
esac

echo
echo "TASK $T DONE. Old folders are in $BK."
echo "Check: every new retrieval summary.csv should have n_reference_notes=36924"
echo "(32 pieces) or n_reference=1323 (MoEmb fold-0, 7 pieces)."
