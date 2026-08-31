#!/bin/bash
# Sweep backbone-lr-scale, proj-hidden, and epochs, one at a time, all built on
# the 20songs/1-bar/tau=0.07 baseline (20songs_1bar, already confirmed working).
# Baseline itself used the defaults: backbone-lr-scale=0.1, proj-hidden=256, epochs=10.

VENV=~/RAModel/.venv/bin/activate

submit() {
    local NAME=$1; shift
    mkdir -p ~/contrastive/runs/${NAME}
    sbatch \
        --job-name="cl_${NAME}" \
        --partition=standard --account=nsfmlw2026 \
        --nodes=1 --cpus-per-task=4 --mem=32G --time=4:00:00 \
        --output="${HOME}/contrastive/runs/slurm_${NAME}_%j.log" \
        --wrap="module load gcc && source ${VENV} && python ~/contrastive/train_contrastive.py \
            --out-dir ~/contrastive/runs/${NAME} \
            --epochs 10 --batch-size 128 --num-workers 4 \
            --max-songs-per-dataset 20 --chunk-bars 1 $*"
}

submit 20songs_1bar_bbscale0    --backbone-lr-scale 0.0
submit 20songs_1bar_bbscale1    --backbone-lr-scale 1.0
submit 20songs_1bar_projhidden64  --proj-hidden 64
submit 20songs_1bar_projhidden512 --proj-hidden 512
submit 20songs_1bar_epochs25    --epochs 25

echo "Submitted 5 jobs: backbone-lr-scale {0.0, 1.0}, proj-hidden {64, 512}, epochs {25} -- all vs. the 20songs_1bar baseline (scale=0.1, proj=256, epochs=10)."
