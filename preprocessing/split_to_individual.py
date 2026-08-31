"""
split_to_individual.py

Splits the large per-dataset JSON files into individual per-song JSON files,
matching the URPattern-Dataset structure where each song has its own .json file.

Output structure:
    datasets/
    ├── bimmuda_processed/
    │   ├── 1950_01_1.json
    │   └── ...
    ├── cmad_processed/
    │   ├── alimountain.json
    │   └── ...
    └── melodyhub_processed/
        ├── melodyhub_train_0.json
        └── ...

Usage:
    python split_to_individual.py \
        --datasets_dir ~/datasets
"""

import os
import json
import argparse


def get_song_filename(song):
    """
    Derive a clean filename from the song's name or metadata.
    Falls back to the song's name field.
    """
    name = song.get("name", "")
    meta = song.get("metadata", {})

    # MelodyHub: name is already like "melodyhub_train_0"
    if name.startswith("melodyhub_"):
        return name

    # BiMMuDa / CMAD: name is a full file path, extract the stem
    # e.g. "/home/.../1950_01_1.mid" -> "1950_01_1"
    basename = os.path.splitext(os.path.basename(name))[0]
    return basename


def split_dataset(json_path, output_dir):
    """
    Read a large JSON file and write one JSON file per song entry.
    """
    print(f"Reading {json_path}...")
    with open(json_path, encoding="utf-8") as f:
        songs = json.load(f)

    os.makedirs(output_dir, exist_ok=True)
    print(f"Writing {len(songs)} individual files to {output_dir}...")

    skipped = 0
    for i, song in enumerate(songs):
        fname = get_song_filename(song)
        if not fname:
            print(f"  [WARN] Could not derive filename for entry {i}, skipping.")
            skipped += 1
            continue

        out_path = os.path.join(output_dir, f"{fname}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(song, f, indent=2)

        if (i + 1) % 10000 == 0:
            print(f"  Written {i + 1}/{len(songs)}...")

    print(f"  Done — {len(songs) - skipped} files written, {skipped} skipped.")
    return len(songs) - skipped


def process_all(datasets_dir):
    datasets = [
        ("bimmuda_processed.json",   "bimmuda_processed"),
        ("cmad_processed.json",      "cmad_processed"),
        ("melodyhub_processed.json", "melodyhub_processed"),
    ]

    total = 0
    for json_file, output_subdir in datasets:
        json_path  = os.path.join(datasets_dir, json_file)
        output_dir = os.path.join(datasets_dir, output_subdir)

        if not os.path.exists(json_path):
            print(f"[SKIP] {json_file} not found, skipping.")
            continue

        count = split_dataset(json_path, output_dir)
        total += count
        print()

    print(f"All done! Total individual files written: {total}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Split large dataset JSONs into individual per-song files."
    )
    parser.add_argument("--datasets_dir", required=True,
                        help="Path to the datasets directory containing the processed JSON files.")
    args = parser.parse_args()
    process_all(args.datasets_dir)
