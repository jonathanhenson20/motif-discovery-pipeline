"""
preprocess_pop909cl.py

Converts POP909-CL MIDI files into the target JSON schema.
Track 0 (piano) = musical score, Track 1 (chords) = annotations (skipped).

Key signature, priority order:
  1. MIDI-embedded key_signature_changes meta events, when present (~30%
     coverage, hand-authored into the score rather than detected).
     Modulation-aware: get_measure_key() looks up whichever meta event was
     active at each measure's own tick, same as bachchorales/barbershop/
     cmad/urmp.
  2. key_audio.txt, POP909's own official per-song key annotation (per the
     dataset's README: "the extracted key change information from the raw
     audio", start_sec/end_sec/key columns) -- present for essentially every
     song and modulation-aware (multiple segments per song where the key
     actually changes). This is the dataset's documented ground truth, not
     a derived/inferred source.
  3. Neither available: key_signature stays None (existing safe-skip
     behavior for key-dependent transforms downstream).

  Earlier version of this script used pop909_data.json (a third-party
  phrase-annotation file, not part of the official POP909 release) as the
  fallback instead of key_audio.txt, on the theory that key_audio.txt's
  audio-chroma detection was unreliable (confuses relative major/minor).
  That was backwards: key_audio.txt is POP909's own official annotation,
  and pop909_data.json's chord-derived key has no particular claim to being
  more accurate -- the two disagreeing doesn't tell you which one is wrong.
  Reverted after real 40-song evaluation showed di/pa_tt collapsing (not
  improving) under the pop909_data.json fallback.

Time signature: POP909 MIDI files sometimes carry a stale/default "1/4"
time-signature event even though the actual notated meter is 4/4 --a known
POP909 quirk, not a real 1-beat meter. Treated as 4/4 when building measure
bins so "1 bar" means an actual musical bar, not 1 beat.

Output: pop909cl_processed.jsonl

Usage:
    python preprocess_pop909cl.py \
        --dataset_dir /scratch/jhenson3/datasets/POP909-CL-Dataset/POP909_processed \
        --output_file /scratch/jhenson3/datasets/pop909cl_processed.jsonl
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
    """Get the active key signature at a given tick from MIDI meta events.
    Returns (key_number, mode), or (None, None) if there are no meta events."""
    active = None
    for ks in key_changes:
        if ks.time <= measure_start_tick:
            active = ks
        else:
            break
    if active is None:
        return None, None
    return key_to_number(active.key_name)


def parse_key_audio(key_audio_path):
    """Parse a POP909 key_audio.txt into a list of (start_sec, end_sec, key_str)
    segments. Returns [] if the file is missing or empty."""
    segments = []
    if not os.path.isfile(key_audio_path):
        return segments
    with open(key_audio_path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) != 3:
                continue
            try:
                start, end = float(parts[0]), float(parts[1])
            except ValueError:
                continue
            segments.append((start, end, parts[2].strip()))
    return segments


def get_measure_key_from_audio(segments, time_sec):
    """Find the key_audio.txt segment covering time_sec. Returns (key_number, mode),
    or (None, None) if time_sec falls outside every segment (e.g. trailing silence
    past the last annotated segment's end)."""
    for start, end, key_str in segments:
        if start <= time_sec <= end:
            return key_to_number(key_str)
    if segments and time_sec > segments[-1][1]:
        return key_to_number(segments[-1][2])
    return None, None


def midi_to_song(midi_path):
    """Read a 3-track POP909 MIDI and return a song dict.

    Track 0 (MELODY) notes are marked is_melody=True.
    Track 1 (BRIDGE) and Track 2 (PIANO) notes are marked is_melody=False.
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
        print(f"  [WARN] No time signature in {midi_path}, skipping.")
        return None

    # --- key: MIDI meta (modulation-aware) > key_audio.txt (official, modulation-aware) > None ---
    key_audio_segments = parse_key_audio(
        os.path.join(os.path.dirname(midi_path), "key_audio.txt"))
    tick_to_time = midi_obj.get_tick_to_time_mapping() if key_audio_segments else None

    def measure_key_at(start_tick):
        if key_changes:
            key_num, mode = get_measure_key(key_changes, start_tick)
            if key_num is not None:
                return key_num, mode
        if key_audio_segments:
            tick_idx = min(int(round(start_tick)), len(tick_to_time) - 1)
            time_sec = tick_to_time[tick_idx]
            return get_measure_key_from_audio(key_audio_segments, time_sec)
        return None, None

    # --- build measure bins from time signature changes ---
    # POP909 sometimes carries a stale "1/4" time-signature event even when
    # the real notated meter is 4/4 -- treat 1/4 as 4/4 so "1 bar" means an
    # actual bar, not 1 beat.
    bins = []
    for i, ts in enumerate(time_sigs):
        end = max_tick if i == len(time_sigs) - 1 else time_sigs[i + 1].time
        numerator = 4 if (ts.numerator == 1 and ts.denominator == 4) else ts.numerator
        measure_length = numerator / ts.denominator * 4 * ticks_per_beat
        bins.extend(np.arange(ts.time, end, measure_length).tolist())
    bins.append(bins[-1] + measure_length)

    # --- build empty measure objects with key signature ---
    measures = []
    for i, (start, end) in enumerate(zip(bins[:-1], bins[1:])):
        key_num, mode = measure_key_at(start)
        measures.append({
            "start":         round(start / ticks_per_beat, 6),
            "dur":           round((end - start) / ticks_per_beat, 6),
            "num":           i + 1,
            "key_signature": key_num,
            "mode":          mode,
            "notes":         [],
        })

    # --- assign notes: only MELODY track (index 0) marked is_melody=True ---
    midi_idx = 0
    for p_idx, inst in enumerate(midi_obj.instruments):
        is_melody_track = (inst.name.upper() == "MELODY" or p_idx == 0)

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
                "is_melody": is_melody_track,
            })
            midi_idx += 1

    final_measures = [m for m in measures if len(m["notes"]) > 0]

    fname = os.path.splitext(os.path.basename(midi_path))[0]
    time_sig_raw = f"{time_sigs[0].numerator}/{time_sigs[0].denominator}"
    time_sig_str = "4/4" if time_sig_raw == "1/4" else time_sig_raw
    song_key, song_mode = measure_key_at(0)

    meta = {
        "dataset":            "POP909",
        "song_id":            fname,
        "time_signature":     time_sig_str,
        "time_signature_raw": time_sig_raw,
        "key_signature":      song_key,
        "mode":               song_mode,
    }

    return {
        "name":     midi_path,
        "metadata": meta,
        "measures": final_measures,
    }


def process_dataset(dataset_dir, output_file, subdirs=False):
    """Process POP909 melody MIDIs.

    subdirs=False: flat directory of .mid files (POP909-CL layout).
    subdirs=True: official POP909 layout, one subdirectory per song
    (POP909/001/001.mid, POP909/001/versions/001-v1.mid, ...) -- only the
    primary {id}/{id}.mid is used, versions/ alternates are skipped since
    they're the same song re-arranged, not independent songs.
    """
    if subdirs:
        midi_paths = []
        for song_id in sorted(os.listdir(dataset_dir)):
            song_dir = os.path.join(dataset_dir, song_id)
            primary = os.path.join(song_dir, f"{song_id}.mid")
            if os.path.isfile(primary):
                midi_paths.append(primary)
    else:
        midi_paths = [
            os.path.join(dataset_dir, f) for f in sorted(os.listdir(dataset_dir))
            if f.lower().endswith(".mid")
        ]

    print(f"Found {len(midi_paths)} MIDI files.")

    written = 0
    skipped = 0
    with open(output_file, "w", encoding="utf-8") as out_f:
        for midi_path in midi_paths:
            song = midi_to_song(midi_path)
            if not song:
                skipped += 1
                continue
            out_f.write(json.dumps(song) + "\n")
            written += 1

            if written % 100 == 0:
                print(f"  Processed {written} songs...")

    print(f"Done — {written} written, {skipped} skipped.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess POP909-CL into target JSON schema.")
    parser.add_argument("--dataset_dir", required=True,
                        help="Path to POP909-Dataset/POP909/ (each song in its own subdirectory)")
    parser.add_argument("--output_file", default="pop909cl_processed.jsonl")
    parser.add_argument("--subdirs", action="store_true",
                        help="Official POP909 layout: one subdirectory per song")
    args = parser.parse_args()
    process_dataset(args.dataset_dir, args.output_file, subdirs=args.subdirs)
