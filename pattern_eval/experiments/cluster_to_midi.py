"""
cluster_to_midi.py

Extract specific bar windows from a song and concatenate into a MIDI file.
Each window is separated by a half-bar rest for clarity.

Usage:
    python cluster_to_midi.py \
        --snippets_dir ~/transformations/snippets/4bar_slide \
        --song         pop909cl__001 \
        --bars         2 7 8 10 17 18 20 26 28 32 \
        --output       cluster11.mid

    python cluster_to_midi.py \
        --snippets_dir ~/transformations/snippets/4bar_slide \
        --song         pop909cl__001 \
        --bars         3 9 11 19 21 27 29 33 \
        --output       cluster12.mid
"""

import os
import json
import argparse
import miditoolkit


def snippet_to_notes(snippet, time_offset_ticks, tpb):
    notes = []
    for m in snippet.get("measures", []):
        m_start = m.get("start", 0)
        for n in m.get("notes", []):
            pitch = n.get("pitch", 60)
            if not (0 <= pitch <= 127):
                continue
            start = time_offset_ticks + round((m_start + n.get("start", 0)) * tpb)
            end   = start + max(round(n.get("dur", 0.25) * tpb), 1)
            notes.append(miditoolkit.Note(velocity=80, pitch=pitch, start=start, end=end))
    return notes


def window_duration_beats(snippet):
    if not snippet.get("measures"):
        return 4.0
    last = snippet["measures"][-1]
    return last.get("start", 0) + last.get("dur", 1.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snippets_dir", required=True)
    parser.add_argument("--song",         required=True)
    parser.add_argument("--bars",         nargs="+", type=int, required=True)
    parser.add_argument("--output",       required=True)
    args = parser.parse_args()

    tpb = 480
    gap_beats = 2.0  # half-bar rest between windows

    midi = miditoolkit.MidiFile()
    midi.ticks_per_beat = tpb
    midi.tempo_changes.append(miditoolkit.TempoChange(tempo=500000, time=0))
    inst = miditoolkit.Instrument(program=0, is_drum=False, name="melody")

    cursor = 0.0  # beats
    snippets_dir = os.path.expanduser(args.snippets_dir)

    for bar in sorted(args.bars):
        fname = f"{args.song}__bar{bar:03d}_original.json"
        path  = os.path.join(snippets_dir, fname)
        if not os.path.exists(path):
            print(f"  [WARN] not found: {fname}")
            continue
        with open(path) as f:
            snippet = json.load(f)

        notes = snippet_to_notes(snippet, round(cursor * tpb), tpb)
        inst.notes.extend(notes)
        cursor += window_duration_beats(snippet) + gap_beats

    inst.notes.sort(key=lambda n: n.start)
    midi.instruments.append(inst)

    out = os.path.expanduser(args.output)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    midi.dump(out)
    print(f"Written: {len(inst.notes)} notes → {out}")


if __name__ == "__main__":
    main()
