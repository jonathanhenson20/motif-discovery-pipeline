"""
build_memmap.py

Converts processed JSONL dataset files into the binary memmap format
used by MidiMemmapDataset. Produces the same file layout as the
URPattern-Dataset memmap:

    <output_dir>/
        starts.dat    float32 [N_notes]
        durs.dat      float32 [N_notes]
        pitches.dat   int16   [N_notes]
        parts.dat     int16   [N_notes]
        drum.dat      bool    [N_notes]
        mnum.dat      int16   [N_notes]
        keys.npy      int16   [N_pieces]   -1 = unknown
        items.npy     int64   [N_pieces, 2]  (start_note_idx, end_note_idx)
        next_idx.npy  int64   [N_pieces]    index of next piece (-1 = last)

Usage:
    python build_memmap.py \\
        --input  /scratch/jhenson3/datasets/processed_jsonl_files/bimmuda_processed.jsonl \\
        --output /scratch/jhenson3/datasets/memmap/bimmuda/train \\
        --split  train --train_frac 0.9

    # Build all datasets into one combined memmap:
    python build_memmap.py \\
        --input  /scratch/jhenson3/datasets/processed_jsonl_files/bimmuda_processed.jsonl \\
                 /scratch/jhenson3/datasets/processed_jsonl_files/pop909cl_processed.jsonl \\
        --output /scratch/jhenson3/datasets/memmap/combined/all
"""

import argparse
import json
import os
import sys
import math
import numpy as np
from pathlib import Path
from tqdm import tqdm


def _extract_key_0_23(measures_raw) -> int:
    """Return 0-23 key or -1 (unknown).

    Handles two JSONL formats:
      - Legacy: ks=0-11, mode='minor' -> relative-major pitch class, needs conversion
      - New:    ks=12-23, mode='minor' -> already encoded as tonic+12, pass through
    """
    for m in measures_raw:
        ks = m.get("key_signature")
        mode = m.get("mode")
        if ks is not None:
            ks = int(ks)
            if ks >= 12:
                return ks  # already 0-23 encoded
            if mode == "minor":
                minor_tonic = (ks - 3 + 12) % 12
                return minor_tonic + 12
            return ks
    return -1


def load_pieces(jsonl_paths):
    """Yield (measures_raw, key_int, dataset_prefix) for every piece."""
    for path in jsonl_paths:
        dataset_prefix = Path(path).stem.replace("_processed", "")
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                measures_raw = d.get("measures", [])
                key = _extract_key_0_23(measures_raw)
                yield measures_raw, key, dataset_prefix


def _top_voice(note_refs, abs_starts):
    """Return ids of notes forming the top voice across absolute time.

    A note is kept only if its pitch is >= the highest currently-sustaining
    note at the time it starts. Ties at the same onset keep only the highest.
    """
    import heapq
    pairs = sorted(zip(abs_starts, note_refs), key=lambda x: (x[0], -x[1]["pitch"]))
    active = []  # min-heap of (-pitch, abs_end)
    kept = set()
    for abs_start, note in pairs:
        abs_end = abs_start + note.get("dur", 0)
        pitch = note["pitch"]
        while active and active[0][1] <= abs_start:
            heapq.heappop(active)
        if not active or pitch >= -active[0][0]:
            kept.add(id(note))
            heapq.heappush(active, (-pitch, abs_end))
    return kept


def _lower_voice(note_refs, abs_starts):
    """At each onset, keep only the lowest-pitched note (extracts Lead from 2-soprano piano staff)."""
    from collections import defaultdict
    onset_groups = defaultdict(list)
    for start, note in zip(abs_starts, note_refs):
        key = round(start * 12)
        onset_groups[key].append(note)
    kept = set()
    for notes in onset_groups.values():
        kept.add(id(min(notes, key=lambda n: n["pitch"])))
    return kept


def extract_melody_notes(measures_raw, dataset_prefix=""):
    """Return list of (mnum, note_dict) for melody-only notes (top voice).

    Mirrors the logic in generate_bar_snippets.py:get_pitches_and_refs so
    training and evaluation see the same melody voice.
    """
    import statistics
    from collections import defaultdict

    # Build mnum lookup once
    mnum_of = {}
    for m in measures_raw:
        mnum = int(m.get("num", 0))
        for n in m.get("notes", []):
            mnum_of[id(n)] = mnum

    # Check for explicit is_melody flags
    flagged = [n for m in measures_raw
               for n in m.get("notes", [])
               if not n.get("drum", False) and n.get("is_melody", False)]

    if flagged:
        note_refs, abs_starts = [], []
        for m in measures_raw:
            m_start = m.get("start", 0)
            for n in m.get("notes", []):
                if not n.get("drum", False) and n.get("is_melody", True):
                    note_refs.append(n)
                    abs_starts.append(m_start + n.get("start", 0))
        kept_ids = _top_voice(note_refs, abs_starts)
        result = [(mnum_of[id(n)], n) for n in note_refs if id(n) in kept_ids]
        result.sort(key=lambda x: (x[0], x[1].get("start", 0)))
        return result

    # Fallback: group by part, pick highest-pitched (or Lead for barbershop)
    parts = defaultdict(list)
    part_abs_starts = defaultdict(list)
    for m in measures_raw:
        m_start = m.get("start", 0)
        for n in m.get("notes", []):
            if not n.get("drum", False):
                p = n.get("part", 0)
                parts[p].append(n)
                part_abs_starts[p].append(m_start + n.get("start", 0))
    if not parts:
        return []

    counts = [len(v) for v in parts.values()]
    median_count = statistics.median(counts)

    if dataset_prefix == "barbershop":
        # Piano staves combine 2 voices (~2x note count). The highest-avg-pitch doubled
        # part is the soprano+lead piano staff. Lead (melody) = lower voice at each onset.
        doubled = {p: v for p, v in parts.items() if len(v) > 1.5 * median_count} or parts
        ranked = sorted(doubled.items(),
                        key=lambda kv: sum(n["pitch"] for n in kv[1]) / len(kv[1]),
                        reverse=True)
        chosen_part = ranked[0][0]
        kept_ids = _lower_voice(parts[chosen_part], part_abs_starts[chosen_part])
        result = [(mnum_of[id(n)], n) for n in parts[chosen_part] if id(n) in kept_ids]
        result.sort(key=lambda x: (x[0], x[1].get("start", 0)))
        return result
    elif dataset_prefix == "urmp" and 0 in parts:
        # Verified by ear (URMP track-listener artifact, see
        # unannotated_pattern_discovery.py's PART0_MELODY_SONGS): part 0 is
        # melody in every one of the 5 duets checked (Jupiter/Sonata/Dance/
        # Allegro/Entertainer). All 44 URMP songs are 2-part duets, so this
        # is used as a blanket convention rather than the highest-avg-pitch
        # heuristic below, which picked a different part for 10/44 songs.
        chosen_part = 0
    else:
        filtered = {p: v for p, v in parts.items()
                    if len(v) <= 1.5 * median_count} or parts
        ranked = sorted(filtered.items(),
                        key=lambda kv: sum(n["pitch"] for n in kv[1]) / len(kv[1]),
                        reverse=True)
        chosen_part = ranked[0][0]

    kept_ids = _top_voice(parts[chosen_part], part_abs_starts[chosen_part])
    result = [(mnum_of[id(n)], n) for n in parts[chosen_part] if id(n) in kept_ids]
    result.sort(key=lambda x: (x[0], x[1].get("start", 0)))
    return result


def build_memmap(jsonl_paths, output_dir, split="all", train_frac=0.9, seed=42,
                 melody_only=False):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- first pass: count total notes ---
    print(f"Pass 1: counting notes (melody_only={melody_only})...")
    pieces_meta = []  # (start_note, end_note, key, dataset_prefix)
    total_notes = 0
    for measures_raw, key, ds_prefix in tqdm(load_pieces(jsonl_paths)):
        if melody_only:
            notes = extract_melody_notes(measures_raw, ds_prefix)
            n = len(notes)
        else:
            n = sum(len(m.get("notes", [])) for m in measures_raw)
        if n == 0:
            continue
        pieces_meta.append((total_notes, total_notes + n, key, ds_prefix))
        total_notes += n

    N = total_notes
    P = len(pieces_meta)
    print(f"  {P} pieces, {N} notes total")

    # --- train/val split ---
    rng = np.random.default_rng(seed)
    order = rng.permutation(P)
    if split == "train":
        indices = order[:math.ceil(P * train_frac)]
    elif split == "val":
        indices = order[math.ceil(P * train_frac):]
    else:
        indices = order  # all

    indices = sorted(indices)
    print(f"  Using {len(indices)} pieces for split='{split}'")

    # --- allocate output arrays ---
    subset_notes = sum(pieces_meta[i][1] - pieces_meta[i][0] for i in indices)

    starts_mm  = np.memmap(output_dir / "starts.dat",  dtype="float32", mode="w+", shape=(subset_notes,))
    durs_mm    = np.memmap(output_dir / "durs.dat",    dtype="float32", mode="w+", shape=(subset_notes,))
    pitches_mm = np.memmap(output_dir / "pitches.dat", dtype="int16",   mode="w+", shape=(subset_notes,))
    parts_mm   = np.memmap(output_dir / "parts.dat",   dtype="int16",   mode="w+", shape=(subset_notes,))
    drum_mm    = np.memmap(output_dir / "drum.dat",    dtype="bool",    mode="w+", shape=(subset_notes,))
    mnum_mm    = np.memmap(output_dir / "mnum.dat",    dtype="int16",   mode="w+", shape=(subset_notes,))

    items    = np.zeros((len(indices), 2), dtype="int64")
    next_idx = np.full(len(indices), -1,  dtype="int64")
    keys_arr = np.full(len(indices), -1,  dtype="int16")

    # --- second pass: write notes ---
    print("Pass 2: writing notes...")
    all_pieces = [
        (m, k, ds) for m, k, ds in load_pieces(jsonl_paths)
        if sum(len(mes.get("notes", [])) for mes in m) > 0
    ]
    note_ptr = 0
    for out_i, src_i in enumerate(tqdm(indices)):
        measures_raw, key, ds_prefix = all_pieces[src_i]
        keys_arr[out_i] = key

        piece_start = note_ptr
        if melody_only:
            for mnum, n in extract_melody_notes(measures_raw, ds_prefix):
                starts_mm[note_ptr]  = float(n.get("start", 0.0))
                durs_mm[note_ptr]    = float(n.get("dur", 0.0))
                pitches_mm[note_ptr] = int(n.get("pitch", 0))
                parts_mm[note_ptr]   = int(n.get("part", 0))
                drum_mm[note_ptr]    = bool(n.get("drum", False))
                mnum_mm[note_ptr]    = mnum
                note_ptr += 1
        else:
            for m in measures_raw:
                mnum = int(m.get("num", 0))
                for n in m.get("notes", []):
                    starts_mm[note_ptr]  = float(n.get("start", 0.0))
                    durs_mm[note_ptr]    = float(n.get("dur", 0.0))
                    pitches_mm[note_ptr] = int(n.get("pitch", 0))
                    parts_mm[note_ptr]   = int(n.get("part", 0))
                    drum_mm[note_ptr]    = bool(n.get("drum", False))
                    mnum_mm[note_ptr]    = mnum
                    note_ptr += 1

        items[out_i] = [piece_start, note_ptr]
        if out_i + 1 < len(indices):
            next_idx[out_i] = out_i + 1

    # --- flush and save index arrays ---
    for mm in [starts_mm, durs_mm, pitches_mm, parts_mm, drum_mm, mnum_mm]:
        mm.flush()

    np.save(output_dir / "items.npy",    items)
    np.save(output_dir / "next_idx.npy", next_idx)
    np.save(output_dir / "keys.npy",     keys_arr)   # int16 array, -1 = unknown

    print(f"Done. Memmap written to {output_dir}")
    print(f"  {len(indices)} pieces, {note_ptr} notes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", nargs="+", required=True,
                        help="One or more JSONL files to convert")
    parser.add_argument("--output", required=True,
                        help="Output directory for memmap files")
    parser.add_argument("--split", choices=["train", "val", "all"], default="all",
                        help="Which split to write (uses --train_frac)")
    parser.add_argument("--train_frac", type=float, default=0.9,
                        help="Fraction of pieces used for train split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--melody_only", action="store_true",
                        help="Store only the extracted melody voice (monophonized)")
    args = parser.parse_args()

    build_memmap(args.input, args.output, args.split, args.train_frac, args.seed,
                 melody_only=args.melody_only)
