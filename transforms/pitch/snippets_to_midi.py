"""
snippets_to_midi.py

Convert snippet JSON files to MIDI so they can be opened in MuseScore.

Usage:
    python snippets_to_midi.py --input_dir ~/transformations/listening/snippets \
                               --output_dir ~/transformations/listening/midi

Each JSON becomes a .mid file with the same stem name.
Timing: start/dur fields are in beats; exported at 120 BPM, 480 ticks/beat.
"""

import os
import sys
from collections import defaultdict
import json
import argparse
import glob
from pathlib import Path

import mido
from mido import MidiFile, MidiTrack, Message, MetaMessage

TICKS_PER_BEAT = 480
BPM = 120
TEMPO = mido.bpm2tempo(BPM)  # microseconds per beat


def beats_to_ticks(beats: float) -> int:
    return int(round(beats * TICKS_PER_BEAT))


def snippet_to_midi(snippet: dict) -> MidiFile:
    mid = MidiFile(ticks_per_beat=TICKS_PER_BEAT)
    track = MidiTrack()
    mid.tracks.append(track)

    track.append(MetaMessage("set_tempo", tempo=TEMPO, time=0))

    # collect all melody notes with absolute tick times
    events = []  # (tick, type, pitch, velocity)
    measures = snippet.get("measures", [])
    first_measure_start = measures[0]["start"] if measures else 0.0

    all_notes = []
    for measure in measures:
        # absolute beat position within the snippet (normalize to 0)
        measure_offset = measure["start"] - first_measure_start
        for note in measure.get("notes", []):
            if not note.get("drum", False):
                all_notes.append({**note, "_abs_start": measure_offset + note["start"]})

    melody_notes = [n for n in all_notes if n.get("is_melody", True)]
    if melody_notes:
        notes_to_export = melody_notes
    else:
        parts = defaultdict(list)
        for n in all_notes:
            parts[n.get("part", 0)].append(n)
        if parts:
            best = max(parts, key=lambda p: sum(n["pitch"] for n in parts[p]) / len(parts[p]))
            notes_to_export = parts[best]
        else:
            notes_to_export = []

    # monophonize: keep only highest pitch at each onset (top voice)
    by_start = defaultdict(list)
    for n in notes_to_export:
        by_start[n["_abs_start"]].append(n)
    notes_to_export = [max(v, key=lambda n: n["pitch"]) for _, v in sorted(by_start.items())]

    for note in notes_to_export:
        abs_start = note["_abs_start"]
        start_ticks = beats_to_ticks(abs_start)
        end_ticks = beats_to_ticks(abs_start + note["dur"])
        pitch = max(0, min(127, int(note["pitch"])))
        events.append((start_ticks, "on",  pitch, 80))
        events.append((end_ticks,   "off", pitch, 0))

    # sort by tick, note_off before note_on at same tick
    events.sort(key=lambda e: (e[0], 0 if e[1] == "off" else 1))

    current_tick = 0
    for tick, etype, pitch, vel in events:
        delta = tick - current_tick
        if etype == "on":
            track.append(Message("note_on",  channel=0, note=pitch, velocity=vel, time=delta))
        else:
            track.append(Message("note_off", channel=0, note=pitch, velocity=0,   time=delta))
        current_tick = tick

    return mid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir",  required=True, help="Dir containing snippet JSON files")
    parser.add_argument("--output_dir", required=True, help="Output dir for MIDI files")
    parser.add_argument("--pattern",    default="*.json", help="Glob pattern for input files")
    args = parser.parse_args()

    in_dir  = os.path.expanduser(args.input_dir)
    out_dir = os.path.expanduser(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    files = sorted(glob.glob(os.path.join(in_dir, args.pattern)))
    print(f"Converting {len(files)} files from {in_dir}")

    ok = 0
    for path in files:
        with open(path) as f:
            snippet = json.load(f)
        mid = snippet_to_midi(snippet)
        out_path = os.path.join(out_dir, Path(path).stem + ".mid")
        mid.save(out_path)
        ok += 1

    print(f"Saved {ok} MIDI files → {out_dir}")


if __name__ == "__main__":
    main()
