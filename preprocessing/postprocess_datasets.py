"""
postprocess_datasets.py

Post-processing script that:
1. Adds key signature to every measure
2. Filters out non-melody notes (for CMAD and POP909)

Modifies individual JSON files in place.

Usage:
    python postprocess_datasets.py \
        --datasets_dir /scratch/jhenson3/datasets
"""

import os
import json
import argparse


# ---------------------------------------------------------------------------
# Key extraction helpers !!!!! UPDATE !!!!!
# ---------------------------------------------------------------------------

def get_key_from_metadata(meta, dataset):
    """Extract a normalized key string from metadata based on dataset."""
    if dataset == "BiMMuDa":
        tonic = meta.get("tonic", "")
        mode  = meta.get("mode", "")
        if tonic and mode:
            return f"{tonic}:{mode.lower()}"
        return ""
    elif dataset == "MelodyHub":
        return meta.get("key", "")
    elif dataset == "BachChorale":
        # keysig is number of sharps (+) or flats (-)
        # convert to a readable string
        keysig = meta.get("keysig", None)
        if keysig is not None:
            return f"keysig:{keysig}"
        return ""
    elif dataset == "POP909":
        return meta.get("key", "")
    elif dataset == "CMAD":
        return ""  # no key available
    return ""


# ---------------------------------------------------------------------------
# Process one JSON file
# ---------------------------------------------------------------------------

def process_song(filepath):
    try:
        with open(filepath, encoding="utf-8") as f:
            content = f.read()
        if not content.strip():
            return False  # skip empty files
        song = json.loads(content)
    except json.JSONDecodeError:
        print(f"  [WARN] Corrupted file, skipping: {filepath}")
        return False

    meta    = song.get("metadata", {})
    dataset = meta.get("dataset", "")

    # --- get key ---
    key = get_key_from_metadata(meta, dataset)

    # --- determine if we need melody filtering ---
    needs_melody_filter = dataset in ("CMAD", "POP909")

    modified = False

    for measure in song.get("measures", []):
        # add key to measure
        if "key" not in measure:
            measure["key"] = key
            modified = True

        # filter to melody-only notes
        if needs_melody_filter:
            original_notes = measure["notes"]
            melody_notes   = [n for n in original_notes if n.get("is_melody", False)]
            if len(melody_notes) != len(original_notes):
                measure["notes"] = melody_notes
                modified = True

    if modified:
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(song, f, indent=2)

    return modified


# ---------------------------------------------------------------------------
# Dataset walker
# ---------------------------------------------------------------------------

DATASET_FOLDERS = [
    "bimmuda_processed",
    "cmad_processed",
    "melodyhub_processed",
    "bachchorale_processed",
    "pop909_processed",
]

def process_all(datasets_dir):
    for folder in DATASET_FOLDERS:
        folder_path = os.path.join(datasets_dir, folder)
        if not os.path.exists(folder_path):
            print(f"[SKIP] {folder} not found.")
            continue

        files = [f for f in os.listdir(folder_path) if f.endswith(".json")]
        print(f"Processing {folder} ({len(files)} files)...")

        modified = 0
        for fname in files:
            fpath = os.path.join(folder_path, fname)
            if process_song(fpath):
                modified += 1

        print(f"  Done — {modified} files modified.")

    print("\nAll datasets post-processed.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Post-process datasets: add key to measures, filter melody notes."
    )
    parser.add_argument("--datasets_dir", required=True,
                        help="Path to datasets directory.")
    args = parser.parse_args()
    process_all(args.datasets_dir)
