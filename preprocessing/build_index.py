"""
build_index.py

Walks all processed dataset folders and generates a full.json index file
listing paths to every individual song JSON file, matching the URPattern
dataset structure.

Output:
    datasets/full.json  ->  list of absolute paths to individual song JSONs

Usage:
    python build_index.py \
        --datasets_dir ~/datasets \
        --output_file  ~/datasets/full.json
"""

import os
import json
import argparse


# folders to include in the index
DATASET_FOLDERS = [
    "bimmuda_processed",
    "cmad_processed",
    "melodyhub_processed",
    "bachchorale_processed",
    "pop909_processed",
]


def build_index(datasets_dir, output_file):
    all_paths = []

    for folder in DATASET_FOLDERS:
        folder_path = os.path.join(datasets_dir, folder)

        if not os.path.exists(folder_path):
            print(f"[SKIP] {folder} not found, skipping.")
            continue

        files = sorted([
            f for f in os.listdir(folder_path)
            if f.endswith(".json")
        ])

        abs_paths = [os.path.abspath(os.path.join(folder_path, f)) for f in files]
        all_paths.extend(abs_paths)
        print(f"  {folder}: {len(files)} files")

    print(f"\nTotal songs indexed: {len(all_paths)}")
    print(f"Writing index to {output_file}...")

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_paths, f, indent=2)

    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build full.json index of all processed song JSON files."
    )
    parser.add_argument("--datasets_dir", required=True,
                        help="Path to the datasets directory.")
    parser.add_argument("--output_file", default=None,
                        help="Path for the output full.json. Defaults to datasets_dir/full.json.")
    args = parser.parse_args()

    output_file = args.output_file or os.path.join(args.datasets_dir, "full.json")
    build_index(args.datasets_dir, output_file)
