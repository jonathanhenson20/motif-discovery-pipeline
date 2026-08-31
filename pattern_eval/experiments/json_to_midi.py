"""
json_to_midi.py

Converts our JSON schema files back to MIDI for listening.

Usage:
    python json_to_midi.py --input ~/transformations/examples/1950_01_1_original.json
    python json_to_midi.py --input_dir ~/transformations/examples --output_dir ~/transformations/midi
"""

import os
import json
import argparse
import miditoolkit


def json_to_midi(song, output_path, bpm=120):
    midi = miditoolkit.MidiFile()
    midi.ticks_per_beat = 480

    # set tempo
    midi.tempo_changes.append(
        miditoolkit.TempoChange(tempo=int(60_000_000 / bpm), time=0)
    )

    # create one instrument track
    inst = miditoolkit.Instrument(program=0, is_drum=False, name="melody")

    ticks_per_beat = midi.ticks_per_beat

    for measure in song["measures"]:
        m_start = measure["start"]
        for note in measure["notes"]:
            if note.get("drum", False):
                continue
            if not note.get("is_melody", True):
                continue

            pitch = note["pitch"]
            if pitch > 127:  # skip drum notes
                continue

            # convert beats to ticks
            abs_start = m_start + note["start"]
            start_tick = int(abs_start * ticks_per_beat)
            end_tick   = int((abs_start + note["dur"]) * ticks_per_beat)

            if end_tick <= start_tick:
                end_tick = start_tick + 1

            inst.notes.append(miditoolkit.Note(
                velocity=80,
                pitch=pitch,
                start=start_tick,
                end=end_tick
            ))

    inst.notes.sort(key=lambda n: n.start)
    midi.instruments.append(inst)
    midi.dump(output_path)


def process(input_path=None, input_dir=None, output_dir=None, bpm=120):
    if input_path:
        # single file
        output_dir = output_dir or os.path.dirname(input_path)
        os.makedirs(output_dir, exist_ok=True)
        fname = os.path.splitext(os.path.basename(input_path))[0]
        output_path = os.path.join(output_dir, fname + ".mid")
        with open(input_path) as f:
            song = json.load(f)
        json_to_midi(song, output_path, bpm)
        print(f"Saved: {output_path}")

    elif input_dir:
        output_dir = output_dir or os.path.join(input_dir, "midi")
        os.makedirs(output_dir, exist_ok=True)
        for fname in sorted(os.listdir(input_dir)):
            if not fname.endswith(".json"):
                continue
            input_path = os.path.join(input_dir, fname)
            output_path = os.path.join(output_dir, fname.replace(".json", ".mid"))
            with open(input_path) as f:
                song = json.load(f)
            json_to_midi(song, output_path, bpm)
            print(f"Saved: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", help="Single JSON file to convert")
    parser.add_argument("--input_dir", help="Directory of JSON files to convert")
    parser.add_argument("--output_dir", help="Output directory for MIDI files")
    parser.add_argument("--bpm", type=int, default=120)
    args = parser.parse_args()

    process(
        input_path=args.input,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        bpm=args.bpm
    )
