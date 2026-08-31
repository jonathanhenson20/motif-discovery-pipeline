#!/bin/bash
#SBATCH --job-name=build_memmaps
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --output=/home/jhenson3/runs/build_memmaps_%j.out
#SBATCH --error=/home/jhenson3/runs/build_memmaps_%j.err
#SBATCH --time=4:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4

module load gcc

PYTHON=/home/jhenson3/RAModel/.venv/bin/python
BUILD=/home/jhenson3/preprocessing/build_memmap.py
JSONL=/scratch/jhenson3/datasets/processed_jsonl_files
OUT=/scratch/jhenson3/datasets/memmap

echo "=== Building memmaps with key support ==="

for dataset in bimmuda pop909cl melodyhub bachchorales; do
    INPUT="$JSONL/${dataset}_processed.jsonl"
    echo ""
    echo "--- $dataset ---"

    $PYTHON $BUILD \
        --input  "$INPUT" \
        --output "$OUT/$dataset/train" \
        --split  train \
        --train_frac 0.9

    $PYTHON $BUILD \
        --input  "$INPUT" \
        --output "$OUT/$dataset/val" \
        --split  val \
        --train_frac 0.9

    echo "$dataset done."
done

echo ""
echo "=== All memmaps built ==="
echo "Output: $OUT"
ls -lh $OUT/
