#!/bin/bash
#SBATCH --job-name=build_memmaps
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --output=/home/jhenson3/preprocessing/slurm_build_memmaps_%j.out
#SBATCH --error=/home/jhenson3/preprocessing/slurm_build_memmaps_%j.err
#SBATCH --time=01:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4

set -e

VENV=/home/jhenson3/RAModel/.venv/bin/python
SCRIPT=/home/jhenson3/preprocessing/build_memmap.py
JSONL=/scratch/jhenson3/datasets/processed_jsonl_files
OUT=/scratch/jhenson3/datasets/memmap

for DS in barlow cocopops essen nottingham; do
    echo "=== Building memmap: $DS ==="
    mkdir -p $OUT/${DS}/train $OUT/${DS}/val
    $VENV $SCRIPT \
        --input  $JSONL/${DS}.jsonl \
        --output $OUT/${DS}/train \
        --split train --train_frac 0.9
    $VENV $SCRIPT \
        --input  $JSONL/${DS}.jsonl \
        --output $OUT/${DS}/val \
        --split val --train_frac 0.9
    echo "=== Done: $DS ==="
done

echo "=== Building combined_full memmap (all 11 datasets) ==="
mkdir -p $OUT/combined_full/train $OUT/combined_full/val

ALL_JSONL="$JSONL/bachchorales_processed.jsonl
           $JSONL/barbershop_processed.jsonl
           $JSONL/bimmuda_processed.jsonl
           $JSONL/cmad_processed.jsonl
           $JSONL/melodyhub_processed.jsonl
           $JSONL/pop909cl_processed.jsonl
           $JSONL/urmp_processed.jsonl
           $JSONL/barlow.jsonl
           $JSONL/cocopops.jsonl
           $JSONL/essen.jsonl
           $JSONL/nottingham.jsonl"

$VENV $SCRIPT \
    --input $ALL_JSONL \
    --output $OUT/combined_full/train \
    --split train --train_frac 0.9

$VENV $SCRIPT \
    --input $ALL_JSONL \
    --output $OUT/combined_full/val \
    --split val --train_frac 0.9

echo "=== Done: combined_full ==="
echo "All memmaps built."
