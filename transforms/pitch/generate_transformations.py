"""
generate_transformations.py

Loads a melody from a JSONL file, applies pitch transformations,
and saves the original + transformed versions as JSON files.

Usage:
    python generate_transformations.py \
        --input /scratch/jhenson3/datasets/processed_jsonl_files/bimmuda_processed.jsonl \
        --output_dir ~/transformations/examples \
        --num_songs 3
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()

import os
import sys
import json
import argparse
import random

sys.path.insert(0, _P.LEGACY_TRANSFORMATIONS)
from pitch_transforms import sp_pt, invert, retrograde, pa, pa_tt


def extract_melody_notes(song):
    """
    Extract melody notes from a song dict.
    Returns list of note dicts with pitch, start, dur, measure_num.
    """
    melody_notes = []
    for measure in song["measures"]:
        for note in measure["notes"]:
            # include note if it's melody (or dataset has no is_melody field)
            if note.get("is_melody", True) and not note.get("drum", False):
                melody_notes.append({
                    "pitch": note["pitch"],
                    "start": note["start"],
                    "dur":   note["dur"],
                    "measure_num": measure["num"],
                    "measure_start": measure["start"],
                    "key_signature": measure.get("key_signature"),
                })
    return melody_notes


def apply_transform_to_song(song, transform_name, **kwargs):
    """
    Apply a pitch transformation to all melody notes in a song.
    Returns a new song dict with transformed pitches.
    """
    import copy
    new_song = copy.deepcopy(song)

    # collect all melody pitches
    pitches = []
    note_refs = []
    for measure in new_song["measures"]:
        for note in measure["notes"]:
            if note.get("is_melody", True) and not note.get("drum", False):
                pitches.append(note["pitch"])
                note_refs.append(note)

    if not pitches:
        return None

    # get key signature from first measure if available
    key_sig = None
    if new_song["measures"]:
        m0 = new_song["measures"][0]
        ks = m0.get("key_signature")
        if ks is not None:
            if m0.get("mode") == "minor" and ks < 12:
                ks = (ks - 3 + 12) % 12 + 12
            key_sig = ks

    # apply transformation
    if transform_name == "sp_pt":
        k = kwargs.get("k", random.choice([i for i in range(-12, 13) if i != 0]))
        transformed = sp_pt(pitches, k)
    elif transform_name == "invert":
        transformed = invert(pitches)
    elif transform_name == "retrograde":
        transformed = retrograde(pitches)
    elif transform_name == "pa":
        transformed = pa(pitches, max_deviation=kwargs.get("max_deviation", 2))
    elif transform_name == "pa_tt":
        n = kwargs.get("n", 1)
        transformed = pa_tt(pitches, key_signature=key_sig, n=n)
        if transformed is None:
            print(f"  [SKIP] PA-TT requires key signature, not available.")
            return None
    else:
        raise ValueError(f"Unknown transform: {transform_name}")

    # write transformed pitches back
    for note, new_pitch in zip(note_refs, transformed):
        note["pitch"] = new_pitch

    # update metadata
    new_song["metadata"]["transformation"] = transform_name
    new_song["metadata"]["original_name"] = song["name"]

    return new_song


def process(input_path, output_dir, num_songs, seed=42):
    os.makedirs(output_dir, exist_ok=True)
    rng = random.Random(seed)

    transforms = ["sp_pt", "invert", "retrograde", "pa", "pa_tt"]

    # load songs from JSONL
    songs = []
    with open(input_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                songs.append(json.loads(line))
            if len(songs) >= num_songs * 10:  # load extra for filtering
                break

    # pick num_songs randomly
    selected = rng.sample(songs, min(num_songs, len(songs)))

    for i, song in enumerate(selected):
        song_id = os.path.splitext(os.path.basename(song["name"]))[0]
        print(f"\nSong {i+1}: {song_id}")

        # save original
        orig_path = os.path.join(output_dir, f"{song_id}_original.json")
        with open(orig_path, "w") as f:
            json.dump(song, f, indent=2)
        print(f"  Saved original -> {orig_path}")

        # apply each transformation
        for transform in transforms:
            new_song = apply_transform_to_song(song, transform)
            if new_song is None:
                continue
            out_path = os.path.join(output_dir, f"{song_id}_{transform}.json")
            with open(out_path, "w") as f:
                json.dump(new_song, f, indent=2)
            print(f"  Saved {transform} -> {out_path}")

    print(f"\nDone! Files saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True,
                        help="Path to processed JSONL file")
    parser.add_argument("--output_dir", default=_os.path.join(_P.LEGACY_TRANSFORMATIONS, "examples"),
                        help="Output directory for transformed JSON files")
    parser.add_argument("--num_songs", type=int, default=3,
                        help="Number of songs to process")
    args = parser.parse_args()

    output_dir = os.path.expanduser(args.output_dir)
    process(args.input, output_dir, args.num_songs)
