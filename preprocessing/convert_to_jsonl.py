"""
convert_to_jsonl.py

Converts individual per-song JSON files into one JSONL file per dataset.
Each line in the JSONL file is a complete song JSON object.

Output structure:
    datasets/
    ├── bimmuda.jsonl
    ├── cmad.jsonl
    ├── melodyhub.jsonl
    ├── bachchorale.jsonl
    ├── pop909.jsonl
    └── full.jsonl  (all datasets combined)

Usage:
    python convert_to_jsonl.py \
        --datasets_dir /scratch/jhenson3/datasets
"""

import os
import json
import argparse


DATASET_FOLDERS = {
    "bimmuda":     "bimmuda_processed",
    "cmad":        "cmad_processed",
    "melodyhub":   "melodyhub_processed",
    "bachchorale": "bachchorale_processed",
    "pop909":      "pop909_processed",
}


def convert_dataset(folder_path, output_path):
    """
    Read all JSON files in folder_path and write to a single JSONL file.
    Returns number of songs written.
    """
    files = sorted([f for f in os.listdir(folder_path) if f.endswith(".json")])
    count = 0

    with open(output_path, "w", encoding="utf-8") as out_f:
        for fname in files:
            fpath = os.path.join(folder_path, fname)
            try:
                with open(fpath, encoding="utf-8") as f:
                    song = json.load(f)
                out_f.write(json.dumps(song) + "\n")
                count += 1
            except Exception as e:
                print(f"  [WARN] Could not read {fname}: {e}")

            if count % 10000 == 0 and count > 0:
                print(f"  {count}/{len(files)} written...")

    return count


def process_all(datasets_dir):
    all_jsonl_paths = []

    for name, folder in DATASET_FOLDERS.items():
        folder_path  = os.path.join(datasets_dir, folder)
        output_path  = os.path.join(datasets_dir, f"{name}.jsonl")

        if not os.path.exists(folder_path):
            print(f"[SKIP] {folder} not found.")
            continue

        files = [f for f in os.listdir(folder_path) if f.endswith(".json")]
        print(f"Converting {folder} ({len(files)} files) -> {name}.jsonl...")
        count = convert_dataset(folder_path, output_path)
        print(f"  Done — {count} songs written.")
        all_jsonl_paths.append(output_path)