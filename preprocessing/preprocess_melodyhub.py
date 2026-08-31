"""
preprocess_melodyhub.py

Converts MelodyHub ABC notation melodies into the target JSON schema.
Writes one JSON file per song directly to avoid memory issues with 262k melodies.

Output structure:
    output_dir/
    ├── melodyhub_train_0.json
    ├── melodyhub_train_1.json
    └── ...

Usage:
    python preprocess_melodyhub.py \
        --dataset_dir ~/datasets/MelodyHub \
        --output_dir  ~/datasets/melodyhub_processed
"""

import os
import json
import argparse
import warnings
warnings.filterwarnings("ignore")

from music21 import converter


# ---------------------------------------------------------------------------
# ABC metadata extraction
# ---------------------------------------------------------------------------

def extract_abc_metadata(abc_str):
    meta = {
        "time_signature":   "",
        "key":              "",
        "sections":         "",
        "bars_per_section": "",
    }
    for line in abc_str.splitlines():
        line = line.strip()
        if line.startswith("M:"):
            meta["time_signature"] = line[2:].strip()
        elif line.startswith("K:"):
            meta["key"] = line[2:].strip()
        elif line.startswith("S:"):
            meta["sections"] = line[2:].strip()
        elif line.startswith("B:"):
            meta["bars_per_section"] = line[2:].strip()
    return meta


# ---------------------------------------------------------------------------
# Core conversion: one ABC string -> one song dict
# ---------------------------------------------------------------------------

def abc_to_song(abc_str, song_name):
    try:
        abc_full = "X:1\n" + abc_str
        score = converter.parse(abc_full, format="abc")
    except Exception:
        return None

    try:
        part = score.parts[0]
        music21_measures = list(part.getElementsByClass("Measure"))
    except Exception:
        return None

    if not music21_measures:
        return None

    meta = extract_abc_metadata(abc_str)
    measures = []
    midi_idx = 0
    current_start = 0.0

    for m_num, m in enumerate(music21_measures, start=1):
        m_dur = float(m.duration.quarterLength)
        if m_dur <= 0:
            continue

        notes = []
        for n in m.notesAndRests:
            n_start = float(n.offset)
            n_dur   = float(n.duration.quarterLength)
            if n_dur <= 0:
                continue

            if n.isRest:
                pitch = 0
            elif hasattr(n, "pitch"):
                pitch = n.pitch.midi
            elif hasattr(n, "pitches"):
                pitch = max(p.midi for p in n.pitches)
            else:
                continue

            notes.append({
                "start":    round(n_start, 6),
                "dur":      round(n_dur, 6),
                "pitch":    pitch,
                "part":     0,
                "drum":     False,
                "midi_idx": midi_idx,
            })
            midi_idx += 1

        measures.append({
            "start": round(current_start, 6),
            "dur":   round(m_dur, 6),
            "num":   m_num,
            "notes": notes,
        })
        current_start += m_dur

    if not measures:
        return None

    return {
        "name":     song_name,
        "metadata": {"dataset": "MelodyHub", **meta},
        "measures": measures,
    }


# ---------------------------------------------------------------------------
# Dataset walker
# ---------------------------------------------------------------------------

def process_file(jsonl_path, split_name, output_dir, start_idx=0):
    count = 0
    skipped = 0

    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("task") != "generation":
                continue

            abc_str   = row.get("output", "")
            song_name = f"melodyhub_{split_name}_{start_idx + count}"
            song      = abc_to_song(abc_str, song_name)

            if song:
                out_path = os.path.join(output_dir, f"{song_name}.json")
                with open(out_path, "w", encoding="utf-8") as out_f:
                    json.dump(song, out_f, indent=2)
                count += 1
            else:
                skipped += 1

            if count % 5000 == 0 and count > 0:
                print(f"  {split_name}: processed {count} melodies...")

    print(f"  {split_name}: done — {count} written, {skipped} skipped.")
    return count


def process_dataset(dataset_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    train_path = os.path.join(dataset_dir, "train.jsonl")
    val_path   = os.path.join(dataset_dir, "validation.jsonl")

    print("Processing train split...")
    train_count = process_file(train_path, "train", output_dir, start_idx=0)

    print("Processing validation split...")
    process_file(val_path, "val", output_dir, start_idx=train_count)

    total = len([f for f in os.listdir(output_dir) if f.endswith(".json")])
    print(f"\nTotal files written: {total}")
    print("Done.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preprocess MelodyHub into individual per-song JSON files."
    )
    parser.add_argument("--dataset_dir", required=True,
                        help="Path to the MelodyHub dataset directory.")
    parser.add_argument("--output_dir", default="melodyhub_processed",
                        help="Directory to write individual song JSON files.")
    args = parser.parse_args()
    process_dataset(args.dataset_dir, args.output_dir)
