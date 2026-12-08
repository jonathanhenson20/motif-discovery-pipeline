"""
preprocess_cmad.py

Converts CMAD test set MIDI files into the target JSON schema.
Only processes songs that have a _melody.txt annotation file.

Uses miditoolkit for measure/note parsing (matching URPattern build_dataset.py)
and mido for raw MIDI channel lookup (needed to match melody annotations).
Key signature extracted from MIDI metadata and encoded as 0-11 + mode
(the raw .mid files carry standard key-signature meta events).

Usage:
    python preprocess_cmad.py \
        --dataset_dir ~/datasets/CMAD \
        --output_file  ~/datasets/cmad_processed.json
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
import mido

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


# ---------------------------------------------------------------------------
# Melody annotation parser
# ---------------------------------------------------------------------------

def parse_melody_txt(melody_path):
    """
    Parse a _melody.txt file into a dict:
        { measure_number (int) -> set of melody channel numbers (ints) }
    Measures with no Chan line get an empty set (no melody).
    """
    melody_map = {}
    current_measure = None

    with open(melody_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("Measure"):
                current_measure = int(line.split()[1])
                if current_measure not in melody_map:
                    melody_map[current_measure] = set()
            elif line.startswith("Chan") and current_measure is not None:
                chan = int(line.split()[1])
                melody_map[current_measure].add(chan)

    return melody_map


# ---------------------------------------------------------------------------
# Build channel lookup from mido
# ---------------------------------------------------------------------------

def build_channel_lookup(midi_path):
    """
    Use mido to build a lookup dict:
        (start_tick, pitch) -> midi_channel

    This lets us match miditoolkit notes (which lack channel info)
    to their raw MIDI channel numbers from the annotation.
    """
    lookup = {}
    mid = mido.MidiFile(midi_path)

    for track in mid.tracks:
        current_tick = 0
        active = {}
        for msg in track:
            current_tick += msg.time
            if msg.type == 'note_on' and msg.velocity > 0:
                active[(msg.channel, msg.note)] = current_tick
            elif msg.type == 'note_off' or (msg.type == 'note_on' and msg.velocity == 0):
                key = (msg.channel, msg.note)
                if key in active:
                    start_tick = active.pop(key)
                    lookup[(start_tick, msg.note)] = msg.channel

    return lookup


# ---------------------------------------------------------------------------
# Core conversion: one MIDI -> one song dict
# ---------------------------------------------------------------------------

# Manual melody track overrides — track index(es) to use as melody.
# None = fall back to channel-annotation method.
# List = use all listed tracks (top voice selected from them).
MELODY_TRACK_OVERRIDE = {
    # unambiguous: named "Melody" / "Vocals" / "Lead"
    "Heaven.mid":           [0],        # "Melody" prog=85
    "lovelyrose.mid":       [0],        # "Melody"
    "moonwish.mid":         [0],        # "Melody"
    "riverside.mid":        [0],        # "Melody"
    "tenderness.mid":       [0],        # "Melody"
    "dontwantanything.mid": [6],        # "Vocals"
    "lovestory.mid":        [0],        # "Lead Vocals"
    "california.mid":       [0],        # "Lead" synth
    "alimountain.mid":      [0,1,2,3,4,5],  # all "Melodies" tracks
    "0adaf64db7fad3f972b4c4b4a7fb77bf.mid": [4],
    "Being.mid":            [2],        # oboe
    "SanFrancisco.mid":     [1],        # Synvox
    "SayYouSayMe.mid":      [3],
    "Venus.mid":            [0],        # vocal
    "areyouhappy.mid":      [1],        # MELODY track
    "autumn.mid":           [0],        # doubled 2 octaves up in track 1 (track 0 is the
                                         # primary line, normal melodic register 47-76;
                                         # track 1 sits at 71-100, an unusually high doubling
                                         # voice) -- using both caused _top_voice to drop 286
                                         # of 688 notes (41.6%) from onset-timing mismatches
                                         # between the two nominally-identical lines
    "confessions.mid":      [5],
    "mayflower.mid":        [4],
    "onmyown.mid":          [0],
    "skyoftaipei.mid":      [0, 2, 3],  # non-overlapping melody lines
    "smalltown.mid":        [0],
    "yesterday.mid":        [3],
}


def midi_to_song(midi_path, melody_map):
    """
    Parse a MIDI file and return a song dict matching the target schema.
    melody_map: dict of measure_number (0-indexed) -> set of melody channel numbers
    """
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
        print(f"  [WARN] No time signature found in {midi_path}, skipping.")
        return None

    # build channel lookup from mido
    channel_lookup = build_channel_lookup(midi_path)

    # --- build measure bins (in ticks) from time signature changes ---
    bins = []
    for i, ts in enumerate(time_sigs):
        end = max_tick if i == len(time_sigs) - 1 else time_sigs[i + 1].time
        measure_length = ts.numerator / ts.denominator * 4 * ticks_per_beat
        bins.extend(np.arange(ts.time, end, measure_length).tolist())
    bins.append(bins[-1] + measure_length)

    # --- build empty measure objects ---
    measures = []
    for i, (start, end) in enumerate(zip(bins[:-1], bins[1:])):
        key_num, mode = get_measure_key(key_changes, start)
        measures.append({
            "start":         start / ticks_per_beat,
            "dur":           (end - start) / ticks_per_beat,
            "num":           i + 1,
            "key_signature": key_num,
            "mode":          mode,
            "notes":         [],
            "_melody_channels": melody_map.get(i, set()),
        })

    # --- determine melody tracks ---
    fname    = os.path.basename(midi_path)
    override = MELODY_TRACK_OVERRIDE.get(fname)  # list of part indices, or None

    # --- assign notes to measures ---
    midi_idx = 0
    for p_idx, inst in enumerate(midi_obj.instruments):
        for note in inst.notes:
            mnum = int(np.digitize(note.start, bins, right=False))
            cur_m = measures[mnum - 1]

            start_beats = note.start / ticks_per_beat
            dur_beats   = (note.end - note.start) / ticks_per_beat

            rel_start = round(start_beats * 12) / 12 - cur_m["start"]
            dur       = max(round(dur_beats * 12), 1) / 12
            pitch     = note.pitch + 127 if inst.is_drum else note.pitch

            if override is not None:
                is_melody = p_idx in override
            else:
                midi_channel = channel_lookup.get((note.start, note.pitch), -1)
                is_melody = midi_channel in cur_m["_melody_channels"]

            cur_m["notes"].append({
                "start":     rel_start,
                "dur":       dur,
                "pitch":     pitch,
                "part":      p_idx,
                "drum":      inst.is_drum,
                "midi_idx":  midi_idx,
                "is_melody": is_melody,
            })
            midi_idx += 1

    # clean up temp field
    for m in measures:
        del m["_melody_channels"]

    song_key, song_mode = get_measure_key(key_changes, 0)

    return {
        "name":     midi_path,
        "metadata": {"dataset": "CMAD", "key_signature": song_key, "mode": song_mode},
        "measures": measures,
    }


# ---------------------------------------------------------------------------
# Dataset walker
# ---------------------------------------------------------------------------

def process_dataset(dataset_dir, output_file):
    test_dir = os.path.join(dataset_dir, "test")

    if not os.path.exists(test_dir):
        print(f"[ERROR] Test directory not found at {test_dir}")
        return

    midi_files = []
    for fname in sorted(os.listdir(test_dir)):
        if not fname.endswith(".mid"):
            continue
        base      = os.path.splitext(fname)[0]
        midi_path = os.path.join(test_dir, fname)
        mel_path  = os.path.join(test_dir, f"{base}_melody.txt")
        if os.path.exists(mel_path):
            midi_files.append((midi_path, mel_path))
        else:
            print(f"  [SKIP] No melody annotation for {fname}")

    print(f"Found {len(midi_files)} annotated MIDI files.")

    songs = []
    for midi_path, mel_path in midi_files:
        fname = os.path.splitext(os.path.basename(midi_path))[0]
        print(f"Processing {fname}...")

        melody_map = parse_melody_txt(mel_path)
        song = midi_to_song(midi_path, melody_map)
        if song:
            songs.append(song)

    print(f"\nSuccessfully processed {len(songs)} songs.")
    print(f"Writing to {output_file}...")
    with open(output_file, "w", encoding="utf-8") as f:
        for song in songs:
            f.write(json.dumps(song) + "\n")
    print("Done.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preprocess CMAD test set into target JSON schema."
    )
    parser.add_argument("--dataset_dir", required=True,
                        help="Path to the CMAD dataset root.")
    parser.add_argument("--output_file", default="cmad_processed.json",
                        help="Path for the output JSON file.")
    args = parser.parse_args()
    process_dataset(args.dataset_dir, args.output_file)
