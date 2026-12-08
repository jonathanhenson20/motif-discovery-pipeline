"""
preprocess_barbershop.py

Converts BarberShop MIDI files into the target JSON schema.
Track naming: s=soprano, a=alto, t=tenor, b=bass + unnamed tracks.
All tracks kept, is_melody left False for every note -- melody extraction
does not use a flag for this dataset. The "soprano" track is actually a
2-hand piano staff combining two voices (~2x the note count of the other
parts); the real melody is the LEFT hand (lower voice at each onset), not
the top note. This is a verified, dataset-specific rule implemented in
build_memmap.py's extract_melody_notes / generate_bar_snippets.py's
melody_only_measures (the "if dataset_prefix == 'barbershop'" branch:
find the doubled-note-count part, then take its lower voice per onset).
Key signature extracted from MIDI metadata and encoded as 0-11 + mode
(the raw .MID files carry standard key-signature meta events).
Outputs a single barbershop.jsonl file (one song per line).

Usage:
    python preprocess_barbershop.py \
        --dataset_dir /scratch/jhenson3/datasets/BarberShop/midi \
        --output_file /scratch/jhenson3/datasets/barbershop.jsonl
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import paths as _P  # noqa: E402
_P.add_code_paths()

import os
import sys
import json
import argparse
import numpy as np
import miditoolkit

sys.path.insert(0, _P.PREPROCESS_CODE)
from key_utils import key_to_number


def get_measure_key(key_changes, measure_start_tick):
    """Get the active key signature at a given tick. Returns (key_number, mode)."""
    active = None
    for ks in key_changes:
        if ks.time <= measure_start_tick:
            active = ks
        else:
            break
    if active is None:
        return None, None
    return key_to_number(active.key_name)


def midi_to_song(midi_path):
    try:
        midi_obj = miditoolkit.MidiFile(midi_path)
    except Exception as e:
        print(f"  [WARN] Could not parse {midi_path}: {e}")
        return None

    time_sigs      = midi_obj.time_signature_changes
    ticks_per_beat = midi_obj.ticks_per_beat
    max_tick       = midi_obj.max_tick
    key_changes    = midi_obj.key_signature_changes

    if len(time_sigs) == 0:
        print(f"  [WARN] No time signature in {midi_path}, skipping.")
        return None

    # deduplicate repeated identical time signatures
    unique_time_sigs = []
    for ts in time_sigs:
        if not unique_time_sigs or \
           ts.numerator != unique_time_sigs[-1].numerator or \
           ts.denominator != unique_time_sigs[-1].denominator:
            unique_time_sigs.append(ts)

    # --- build measure bins ---
    bins = []
    for i, ts in enumerate(unique_time_sigs):
        end = max_tick if i == len(unique_time_sigs) - 1 else unique_time_sigs[i + 1].time
        measure_length = ts.numerator / ts.denominator * 4 * ticks_per_beat
        bins.extend(np.arange(ts.time, end, measure_length).tolist())
    bins.append(bins[-1] + measure_length)

    # --- build empty measure objects ---
    measures = []
    for i, (start, end) in enumerate(zip(bins[:-1], bins[1:])):
        key_num, mode = get_measure_key(key_changes, start)
        measures.append({
            "start":         round(start / ticks_per_beat, 6),
            "dur":           round((end - start) / ticks_per_beat, 6),
            "num":           i + 1,
            "key_signature": key_num,
            "mode":          mode,
            "notes":         [],
        })

    # --- assign notes to measures ---
    midi_idx = 0
    for p_idx, inst in enumerate(midi_obj.instruments):
        track_name = inst.name.strip().lower()

        for note in inst.notes:
            mnum = int(np.digitize(note.start, bins, right=False))
            if mnum < 1 or mnum > len(measures):
                continue
            cur_m = measures[mnum - 1]

            start_beats = note.start / ticks_per_beat
            dur_beats   = (note.end - note.start) / ticks_per_beat

            rel_start = round(start_beats * 12) / 12 - cur_m["start"]
            dur       = max(round(dur_beats * 12), 1) / 12
            pitch     = note.pitch + 127 if inst.is_drum else note.pitch

            cur_m["notes"].append({
                "start":     rel_start,
                "dur":       dur,
                "pitch":     pitch,
                "part":      p_idx,
                "drum":      inst.is_drum,
                "midi_idx":  midi_idx,
                "is_melody": False,
                "voice":     track_name if track_name else "unknown",
            })
            midi_idx += 1

    final_measures = [m for m in measures if len(m["notes"]) > 0]

    fname = os.path.splitext(os.path.basename(midi_path))[0]
    time_sig_str = f"{unique_time_sigs[0].numerator}/{unique_time_sigs[0].denominator}"
    song_key, song_mode = get_measure_key(key_changes, 0)

    meta = {
        "dataset":        "BarberShop",
        "filename":       fname,
        "time_signature": time_sig_str,
        "key_signature":  song_key,
        "mode":           song_mode,
        "voices":         [i.name.strip() for i in midi_obj.instruments],
    }

    return {
        "name":     midi_path,
        "metadata": meta,
        "measures": final_measures,
    }


def process_dataset(dataset_dir, output_file):
    midi_files = sorted([
        f for f in os.listdir(dataset_dir)
        if f.upper().endswith(".MID")
    ])

    print(f"Found {len(midi_files)} MIDI files.")

    written = 0
    skipped = 0
    with open(output_file, "w", encoding="utf-8") as out_f:
        for fname in midi_files:
            midi_path = os.path.join(dataset_dir, fname)
            song = midi_to_song(midi_path)
            if not song:
                skipped += 1
                continue
            out_f.write(json.dumps(song) + "\n")
            written += 1

    print(f"Done — {written} written, {skipped} skipped.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess BarberShop into target JSON schema.")
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--output_file", default="barbershop.jsonl")
    args = parser.parse_args()
    process_dataset(args.dataset_dir, args.output_file)
