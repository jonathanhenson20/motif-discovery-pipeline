#!/bin/bash
#SBATCH --job-name=build_combined
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --output=/home/jhenson3/runs/build_combined_%j.out
#SBATCH --error=/home/jhenson3/runs/build_combined_%j.err
#SBATCH --time=2:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4

module load gcc

PYTHON=/home/jhenson3/RAModel/.venv/bin/python
BUILD=/home/jhenson3/preprocessing/build_memmap.py
JSONL=/scratch/jhenson3/datasets/processed_jsonl_files
OUT=/scratch/jhenson3/datasets/memmap
TMP=/scratch/jhenson3/datasets/tmp_melodyhub

# Cap melodyhub at 5000 songs (225k total is too large)
echo "Capping melodyhub at 5000 songs..."
mkdir -p $TMP
head -n 1000 $JSONL/melodyhub_processed.jsonl > $TMP/melodyhub_1k.jsonl

echo "=== Building combined memmap (all 7 datasets) ==="

for SPLIT in train val; do
    echo "--- $SPLIT ---"
    $PYTHON $BUILD \
        --input \
            "$JSONL/bimmuda_processed.jsonl" \
            "$JSONL/pop909cl_processed.jsonl" \
            "$JSONL/bachchorales_processed.jsonl" \
            "$JSONL/cmad_processed.jsonl" \
            "$JSONL/barbershop_processed.jsonl" \
            "$JSONL/urmp_processed.jsonl" \
            "$TMP/melodyhub_1k.jsonl" \
        --output "$OUT/combined/$SPLIT" \
        --split  $SPLIT \
        --train_frac 0.9
done

rm -rf $TMP
echo "Combined memmap built."
ls -lh "$OUT/combined/train/"
