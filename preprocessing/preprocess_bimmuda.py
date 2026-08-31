"""
preprocess_bimmuda.py

Converts BiMMuDa MIDI files into JSON, using the same
miditoolkit-based logic as URPattern-Dataset's build_dataset.py.

Output schema per song:
{
    "name": <filepath>,
    "metadata": {
        "title":          str,
        "artist":         str,
        "year":           str,
        "position":       str,
        "genre_broad":    str,
        "genre_specific": str,
        "tonic":          str,
        "mode":           str,
        "bpm":            str,
        "time_signature": str,
        "melody_type":    str,   # "full", "verse", "chorus", "bridge", etc.
        "num_bars":       str,
        "pickup":         str,
        "second_ts":      str,
    },
    "measures": [
        {
            "start": float,   # in beats (quarter notes) from song start
            "dur":   float,   # in beats
            "num":   int,     # 1-indexed
            "notes": [
                {
                    "start":    float,  # relative to measure start, in beats
                    "dur":      float,  # in beats
                    "pitch":    int,    # MIDI pitch (drum notes get +127)
                    "part":     int,    # instrument/track index
                    "drum":     bool,
                    "midi_idx": int     # global note index across song
                }
            ]
        }
    ]
}

Usage:
    python preprocess_bimmuda.py \
        --dataset_dir ~/datasets/BiMMuDa \
        --output_file  bimmuda_processed.json
"""

import os
import csv
import json
import argparse
import numpy as np
import miditoolkit


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------

def load_per_song_metadata(csv_path):
    """
    Returns dict keyed by song_id e.g. "1950_01" -> row dict.
    Song ID is built from Year + zero-padded Position columns.
    """
    metadata = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)  # comma-delimited
        for row in reader:
            year = row.get("Year", "").strip()
            pos  = row.get("Position", "").strip().zfill(2)
            if year and pos:
                song_id = f"{year}_{pos}"
                metadata[song_id] = row
    return metadata


def load_per_melody_metadata(csv_path):
    """
    Returns dict keyed by melody_id e.g. "1950_01_1" -> row dict.
    """
    metadata = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)  # comma-delimited
        for row in reader:
            melody_id = row.get("Melody ID", "").strip()
            if melody_id:
                metadata[melody_id] = row
    return metadata


# ---------------------------------------------------------------------------
# Core conversion: one MIDI -> one song dict
# Mirrors build_dataset.py's build_piece() exactly
# ---------------------------------------------------------------------------

def midi_to_song(midi_path, song_meta, melody_meta):
    """
    Parse a MIDI file and return a song dict matching the target schema.
    Uses the same miditoolkit logic as URPattern build_dataset.py.
    """
    try:
        midi_obj = miditoolkit.MidiFile(midi_path)
    except Exception as e:
        print(f"  [WARN] Could not parse {midi_path}: {e}")
        return None

    time_sigs      = midi_obj.time_signature_changes
    ticks_per_beat = midi_obj.ticks_per_beat
    max_tick       = midi_obj.max_tick

    if len(time_sigs) == 0:
        print(f"  [WARN] No time signature found in {midi_path}, skipping.")
        return None

    # --- build measure bins (in ticks) from time signature changes ---
    # exactly mirrors build_dataset.py
    bins = []
    for i, ts in enumerate(time_sigs):
        end = max_tick if i == len(time_sigs) - 1 else time_sigs[i + 1].time
        measure_length = ts.numerator / ts.denominator * 4 * ticks_per_beat
        bins.extend(np.arange(ts.time, end, measure_length).tolist())
    bins.append(bins[-1] + measure_length)

    # --- build empty measure objects ---
    measures = []
    for i, (start, end) in enumerate(zip(bins[:-1], bins[1:])):
        measures.append({
            "start": start / ticks_per_beat,
            "dur":   (end - start) / ticks_per_beat,
            "num":   i + 1,
            "notes": [],
        })

    # --- assign notes to measures ---
    midi_idx = 0
    for p_idx, inst in enumerate(midi_obj.instruments):
        for note in inst.notes:
            # which measure does this note belong to?
            mnum = int(np.digitize(note.start, bins, right=False))
            cur_m = measures[mnum - 1]

            start_beats = note.start / ticks_per_beat
            dur_beats   = (note.end - note.start) / ticks_per_beat

            # mirror exact rounding from build_dataset.py
            rel_start = round(start_beats * 12) / 12 - cur_m["start"]
            dur       = max(round(dur_beats * 12), 1) / 12
            pitch     = note.pitch + 127 if inst.is_drum else note.pitch

            cur_m["notes"].append({
                "start":    rel_start,
                "dur":      dur,
                "pitch":    pitch,
                "part":     p_idx,
                "drum":     inst.is_drum,
                "midi_idx": midi_idx,
            })
            midi_idx += 1

    # --- doesn't drop empty measures! (BiMMuDa intentionally has blank ones)
    final_measures = measures

    # --- build metadata block ---
    meta_block = {
        "title":          "",
        "artist":         "",
        "year":           "",
        "position":       "",
        "genre_broad":    "",
        "genre_specific": "",
        "tonic":          "",
        "mode":           "",
        "bpm":            "",
        "time_signature": "",
        "melody_type":    "",
        "num_bars":       "",
        "pickup":         "",
        "second_ts":      "",
    }

    if song_meta:
        meta_block.update({
            "title":          song_meta.get("Title", ""),
            "artist":         song_meta.get("Artist", ""),
            "year":           song_meta.get("Year", ""),
            "position":       song_meta.get("Position", ""),
            "genre_broad":    song_meta.get("Genre (Broad 1)", ""),
            "genre_specific": song_meta.get("Genre (Specific 1)", ""),
            "tonic":          song_meta.get("Tonic 1", ""),
            "mode":           song_meta.get("Mode 1", ""),
            "bpm":            song_meta.get("BPM 1", ""),
            "time_signature": song_meta.get("Time Signature 1", ""),
        })

    if melody_meta:
        meta_block.update({
            "melody_type":    melody_meta.get("Type", ""),
            "num_bars":       melody_meta.get("Number of Bars", ""),
            "pickup":         melody_meta.get("Pickup?", ""),
            "second_ts":      melody_meta.get("Second TS?", ""),
            # override time sig with per-melody value if present
            "time_signature": melody_meta.get("Time Signature", "")
                              or meta_block["time_signature"],
        })

    return {
        "name":     midi_path,
        "metadata": meta_block,
        "measures": final_measures,
    }


# ---------------------------------------------------------------------------
# Dataset walker
# ---------------------------------------------------------------------------

def process_dataset(dataset_dir, output_file):
    metadata_dir   = os.path.join(dataset_dir, "metadata")
    per_song_csv   = os.path.join(metadata_dir, "bimmuda_per_song_metadata.csv")
    per_melody_csv = os.path.join(metadata_dir, "bimmuda_per_melody_metadata.csv")

    print("Loading metadata CSVs...")
    per_song   = load_per_song_metadata(per_song_csv)   if os.path.exists(per_song_csv)   else {}
    per_melody = load_per_melody_metadata(per_melody_csv) if os.path.exists(per_melody_csv) else {}

    if not per_song:
        print(f"  [WARN] per-song CSV not found or empty at {per_song_csv}")
    if not per_melody:
        print(f"  [WARN] per-melody CSV not found or empty at {per_melody_csv}")

    # --- walk directory structure: bimmuda_dataset/YEAR/POSITION/*.mid ---
    data_dir   = os.path.join(dataset_dir, "bimmuda_dataset")
    midi_files = []
    for year in sorted(os.listdir(data_dir)):
        year_path = os.path.join(data_dir, year)
        if not os.path.isdir(year_path):
            continue
        for position in sorted(os.listdir(year_path)):
            pos_path = os.path.join(year_path, position)
            if not os.path.isdir(pos_path):
                continue
            for fname in sorted(os.listdir(pos_path)):
                if fname.endswith(".mid"):
                    midi_files.append(os.path.join(pos_path, fname))

    print(f"Found {len(midi_files)} MIDI files.")

    songs = []
    for midi_path in midi_files:
        fname     = os.path.splitext(os.path.basename(midi_path))[0]  # e.g. "1950_01_1"
        song_id   = "_".join(fname.split("_")[:2])                     # e.g. "1950_01"

        song_meta   = per_song.get(song_id)
        melody_meta = per_melody.get(fname)  # None for _full entries (not in per-melody CSV)

        if not song_meta:
            print(f"  [WARN] No per-song metadata for {song_id}")
        # _full entries won't be in per-melody CSV — that's expected, no warning needed
        if not melody_meta and not fname.endswith("_full"):
            print(f"  [WARN] No per-melody metadata for {fname}")

        print(f"Processing {fname}...")
        song = midi_to_song(midi_path, song_meta, melody_meta)
        if song:
            songs.append(song)

    print(f"\nSuccessfully processed {len(songs)} songs.")
    print(f"Writing to {output_file}...")
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(songs, f, indent=2)
    print("Done.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preprocess BiMMuDa into target JSON schema."
    )
    parser.add_argument("--dataset_dir", required=True,
                        help="Path to the cloned BiMMuDa repository root.")
    parser.add_argument("--output_file", default="bimmuda_processed.json",
                        help="Path for the output JSON file.")
    args = parser.parse_args()
    process_dataset(args.dataset_dir, args.output_file)
