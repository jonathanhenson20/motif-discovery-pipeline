#!/bin/bash
# Full factorial grid: backbone-lr-scale {0.0, 0.1, 1.0} x proj-hidden {64, 256, 512}
# x epochs {10, 25} = 18 combinations, all at 20songs/1-bar/tau=0.07. Skips the
# 6 combos already run individually (baseline + the 5 one-at-a-time sweep jobs).

VENV=~/RAModel/.venv/bin/activate

submit() {
    local NAME=$1 SCALE=$2 PROJ=$3 EP=$4
    mkdir -p "${HOME}/contrastive/runs/${NAME}"
    sbatch \
        --job-name="cl_${NAME}" \
        --partition=standard --account=nsfmlw2026 \
        --nodes=1 --cpus-per-task=4 --mem=32G --time=4:00:00 \
        --output="${HOME}/contrastive/runs/slurm_${NAME}_%j.log" \
        --wrap="module load gcc && source ${VENV} && python ${HOME}/contrastive/train_contrastive.py \
            --out-dir ${HOME}/contrastive/runs/${NAME} \
            --batch-size 128 --num-workers 4 \
            --max-songs-per-dataset 20 --chunk-bars 1 \
            --backbone-lr-scale ${SCALE} --proj-hidden ${PROJ} --epochs ${EP}"
}

# already-run combos (scale, proj, epochs) -> skip these 6:
#   (0.1, 256, 10) baseline=20songs_1bar
#   (0.0, 256, 10) 20songs_1bar_bbscale0
#   (1.0, 256, 10) 20songs_1bar_bbscale1
#   (0.1, 64,  10) 20songs_1bar_projhidden64
#   (0.1, 512, 10) 20songs_1bar_projhidden512
#   (0.1, 256, 25) 20songs_1bar_epochs25

COUNT=0
for SCALE in 0.0 0.1 1.0; do
    for PROJ in 64 256 512; do
        for EP in 10 25; do
            if [[ "$SCALE" == "0.1" && "$PROJ" == "256" && "$EP" == "10" ]]; then continue; fi
            if [[ "$SCALE" == "0.0" && "$PROJ" == "256" && "$EP" == "10" ]]; then continue; fi
            if [[ "$SCALE" == "1.0" && "$PROJ" == "256" && "$EP" == "10" ]]; then continue; fi
            if [[ "$SCALE" == "0.1" && "$PROJ" == "64"  && "$EP" == "10" ]]; then continue; fi
            if [[ "$SCALE" == "0.1" && "$PROJ" == "512" && "$EP" == "10" ]]; then continue; fi
            if [[ "$SCALE" == "0.1" && "$PROJ" == "256" && "$EP" == "25" ]]; then continue; fi

            NAME="20songs_1bar_bb${SCALE}_proj${PROJ}_ep${EP}"
            submit "$NAME" "$SCALE" "$PROJ" "$EP"
            COUNT=$((COUNT + 1))
        done
    done
done

echo "Submitted ${COUNT} jobs to complete the 18-combination grid (6 already done)."
