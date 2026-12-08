"""
generate_bar_snippets.py

Reads songs from one or more JSONL files, picks one random bar-window per song,
applies one random pitch transformation, and saves (original, transformed) pairs
as JSON files for inference and visualization.

Output (one pair per song):
    {output_dir}/
        {song_id}_original.json
        {song_id}_{transform}.json

Usage:
    python generate_bar_snippets.py \
        --inputs /scratch/.../bimmuda_processed.jsonl \
                 /scratch/.../pop909cl_processed.jsonl \
        --output_dir ~/transformations/snippets/2bar \
        --bar_len 2 \
        --seed 42

    # Multiple bar lengths at once:
    python generate_bar_snippets.py \
        --inputs /scratch/.../bimmuda_processed.jsonl \
        --output_dir ~/transformations/snippets \
        --bar_len 2 4 \
        --seed 42
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()

import os
import sys
import json
import copy
import random
import argparse
from pathlib import Path

sys.path.insert(0, _P.LEGACY_TRANSFORMATIONS)
from pitch_transforms import sp_pt, ci, di, retrograde, pa, pa_tt

# di_simple / pa_tt_simple removed entirely (2026-07-14): the keyless
# no-key pools fall back to ci (exact, key-free) instead of the twin-swap
# approximations.
TRANSFORMS_WITH_KEY = ["sp_pt", "ci", "di", "retrograde", "pa", "pa_tt"]
TRANSFORMS_NO_KEY   = ["sp_pt", "ci", "retrograde", "pa"]


def apply_transform(pitches, key_sig, rng, name):
    if name == "sp_pt":
        k = rng.choice([x for x in range(-12, 13) if x != 0])
        return sp_pt(pitches, k), name
    elif name == "ci":
        return ci(pitches), name
    elif name == "di":
        result = di(pitches, key_signature=key_sig)
        if result is None:
            return ci(pitches), "ci"
        return result, name
    elif name == "retrograde":
        return retrograde(pitches), name
    elif name == "pa":
        return pa(pitches, max_deviation=2), name
    else:  # pa_tt
        n = rng.choice([-2, -1, 1, 2])
        result = pa_tt(pitches, key_signature=key_sig, n=n)
        if result is None:
            k = rng.choice([x for x in range(-12, 13) if x != 0])
            return sp_pt(pitches, k), "sp_pt"
        return result, name


def pick_transforms(key_sig, rng, n=3):
    """Pick n distinct transforms without replacement."""
    pool = TRANSFORMS_WITH_KEY if key_sig is not None else TRANSFORMS_NO_KEY
    return rng.sample(pool, min(n, len(pool)))


def pick_window(measures, bar_len, rng):
    """Pick one random non-overlapping window of bar_len measures."""
    n = len(measures)
    if n < bar_len:
        return None
    starts = list(range(0, n - bar_len + 1, bar_len))
    start = rng.choice(starts)
    return measures[start : start + bar_len]


def all_windows(measures, bar_len, step=None):
    """Return sliding windows of bar_len measures. step defaults to bar_len (non-overlapping)."""
    n = len(measures)
    s = step if step is not None else bar_len
    return [measures[i : i + bar_len] for i in range(0, n - bar_len + 1, s)]


def _top_voice_ids(note_refs, abs_starts):
    """Return set of id()s of notes that form the top voice.

    note_refs: list of original note dicts (identity tracked via id())
    abs_starts: corresponding absolute start times (beats)

    A note is kept if its pitch is >= the highest currently-sustaining note
    at the moment it starts. Ties at the same onset keep only the highest.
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


def _lower_voice_ids(note_refs, abs_starts):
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


def melody_only_measures(measures, dataset_prefix=""):
    """Return measures containing only the extracted melody voice (monophonized).

    Mirrors the note-selection logic in get_pitches_and_refs so the snippet
    saved to disk matches exactly what get_pitches_and_refs extracts.
    """
    import statistics
    from collections import defaultdict

    # Check if any note has is_melody=True
    flagged = [n for m in measures for n in m.get("notes", [])
               if not n.get("drum", False) and n.get("is_melody", False)]

    if flagged:
        note_refs, abs_starts = [], []
        for m in measures:
            m_start = m.get("start", 0)
            for note in m.get("notes", []):
                if not note.get("drum", False) and note.get("is_melody", True):
                    note_refs.append(note)
                    abs_starts.append(m_start + note.get("start", 0))
        melody_ids = _top_voice_ids(note_refs, abs_starts)
        return [{**m, "notes": [n for n in m.get("notes", []) if id(n) in melody_ids]}
                for m in measures]

    # Fallback: group by part, pick top voice (or Lead for barbershop)
    parts = defaultdict(list)
    part_abs_starts = defaultdict(list)
    for m in measures:
        m_start = m.get("start", 0)
        for note in m.get("notes", []):
            if not note.get("drum", False):
                p = note.get("part", 0)
                parts[p].append(note)
                part_abs_starts[p].append(m_start + note.get("start", 0))
    if not parts:
        return measures

    counts = [len(v) for v in parts.values()]
    median_count = statistics.median(counts)

    if dataset_prefix == "barbershop":
        # Piano staves combine 2 voices (doubled count). Find highest-avg-pitch doubled part
        # = soprano+lead piano staff. Extract Lead as the lower voice at each onset.
        doubled = {p: v for p, v in parts.items() if len(v) > 1.5 * median_count} or parts
        ranked = sorted(doubled.items(),
                        key=lambda kv: sum(n["pitch"] for n in kv[1]) / len(kv[1]),
                        reverse=True)
        chosen_part = ranked[0][0]
        kept_ids = _lower_voice_ids(parts[chosen_part], part_abs_starts[chosen_part])
    elif dataset_prefix == "urmp" and 0 in parts:
        # Verified by ear (URMP track-listener artifact, see
        # unannotated_pattern_discovery.py's PART0_MELODY_SONGS): part 0 is
        # melody in every one of the 5 duets checked (Jupiter/Sonata/Dance/
        # Allegro/Entertainer). All 44 URMP songs are 2-part duets, so this
        # is used as a blanket convention rather than the highest-avg-pitch
        # heuristic below, which picked a different part for 10/44 songs.
        chosen_part = 0
        kept_ids = _top_voice_ids(parts[chosen_part], part_abs_starts[chosen_part])
    else:
        filtered = {p: v for p, v in parts.items() if len(v) <= 1.5 * median_count} or parts
        ranked = sorted(filtered.items(),
                        key=lambda kv: sum(n["pitch"] for n in kv[1]) / len(kv[1]),
                        reverse=True)
        chosen_part = ranked[0][0]
        kept_ids = _top_voice_ids(parts[chosen_part], part_abs_starts[chosen_part])

    return [{**m, "notes": [n for n in m.get("notes", []) if id(n) in kept_ids]}
            for m in measures]


def write_pitches_to_snippet(measures, new_pitches, dataset_prefix=""):
    """Write transformed pitches into the actual note dicts in measures (in place).

    Mirrors the note-selection logic of get_pitches_and_refs but keeps real
    references instead of copies, so modifications persist in the saved JSON.
    """
    from collections import defaultdict
    import statistics

    melody_refs = []
    for m in measures:
        m_start = m.get("start", 0)
        for note in m.get("notes", []):
            if not note.get("drum", False) and note.get("is_melody", True):
                melody_refs.append((note, m_start + note.get("start", 0)))

    if melody_refs:
        by_start = defaultdict(list)
        for note, abs_start in melody_refs:
            by_start[abs_start].append(note)
        selected = []
        for start in sorted(by_start):
            top = max(by_start[start], key=lambda n: n["pitch"])
            selected.append(top)
        for note, p in zip(selected, new_pitches):
            note["pitch"] = p
        return

    # Fallback for datasets where is_melody is False (e.g. URMP, barbershop)
    parts = defaultdict(list)
    for m in measures:
        for note in m.get("notes", []):
            if not note.get("drum", False):
                parts[note.get("part", 0)].append(note)
    if not parts:
        return

    counts = [len(v) for v in parts.values()]
    median_count = statistics.median(counts)

    if dataset_prefix == "barbershop":
        doubled = {p: v for p, v in parts.items() if len(v) > 1.5 * median_count} or parts
        ranked = sorted(doubled.items(),
                        key=lambda kv: sum(n["pitch"] for n in kv[1]) / len(kv[1]),
                        reverse=True)
        chosen = ranked[0][1]
        chosen_abs = [m.get("start", 0) + n.get("start", 0)
                      for m in measures for n in m.get("notes", [])
                      if not n.get("drum", False) and n.get("part", 0) == ranked[0][0]]
        kept_ids = _lower_voice_ids(chosen, chosen_abs)
        chosen = [n for n in chosen if id(n) in kept_ids]
    else:
        filtered = {p: v for p, v in parts.items() if len(v) <= 1.5 * median_count}
        if not filtered:
            filtered = parts
        ranked = sorted(filtered.items(),
                        key=lambda kv: sum(n["pitch"] for n in kv[1]) / len(kv[1]),
                        reverse=True)
        chosen = ranked[0][1]

    by_start = defaultdict(list)
    for note in chosen:
        by_start[note.get("start", 0)].append(note)
    selected = []
    for start in sorted(by_start):
        top = max(by_start[start], key=lambda n: n["pitch"])
        selected.append(top)
    for note, p in zip(selected, new_pitches):
        note["pitch"] = p


def get_key_sig(measure):
    """Read key_signature from a measure dict, normalized to the 0-23 convention
    pitch_transforms.py expects (0-11 major tonic, 12-23 minor tonic+12; see
    key_utils.key_to_number).

    Historical note: bimmuda/melodyhub JSONLs generated before the
    key_utils.py tonic-encoding fix stored minor keys as the relative-major
    pitch class (0-11) with mode='minor' instead of tonic+12. This helper
    still defends against that stale encoding (minor_tonic = (relative_major_pc
    - 3 + 12) % 12) so it's safe to call on old or regenerated data alike --
    correctly-encoded minor keys (ks >= 12) pass through unchanged.
    """
    ks = measure.get("key_signature")
    if ks is None:
        return None
    if measure.get("mode") == "minor" and ks < 12:
        minor_tonic = (ks - 3 + 12) % 12
        return minor_tonic + 12
    return ks


def _monophonize(notes):
    """Keep only the highest pitch at each onset time (top voice extraction)."""
    from collections import defaultdict
    by_start = defaultdict(list)
    for n in notes:
        by_start[n["start"]].append(n)
    result = []
    for start in sorted(by_start):
        top = max(by_start[start], key=lambda n: n["pitch"])
        result.append(top)
    return result


def get_pitches_and_refs(measures, dataset_prefix=""):
    note_refs, abs_starts = [], []
    for m in measures:
        m_start = m.get("start", 0)
        for note in m.get("notes", []):
            if not note.get("drum", False) and note.get("is_melody", True):
                note_refs.append(note)
                abs_starts.append(m_start + note["start"])
    if note_refs:
        kept_ids = _top_voice_ids(note_refs, abs_starts)
        kept = sorted(
            [(abs_starts[i], note_refs[i]) for i in range(len(note_refs)) if id(note_refs[i]) in kept_ids],
            key=lambda x: x[0]
        )
        refs = [{**n, "start": a} for a, n in kept]
        pitches = [n["pitch"] for n in refs]
        return pitches, refs

    # fallback: is_melody is explicitly False for all notes (e.g. URMP)
    # group by part, exclude doubled tracks (note count > 1.5× median)
    from collections import defaultdict
    import statistics
    pitches, refs = [], []
    parts = defaultdict(list)
    for m in measures:
        for note in m.get("notes", []):
            if not note.get("drum", False):
                parts[note.get("part", 0)].append(note)
    if not parts:
        return pitches, refs

    counts = [len(v) for v in parts.values()]
    median_count = statistics.median(counts)

    if dataset_prefix == "barbershop":
        doubled = {p: v for p, v in parts.items() if len(v) > 1.5 * median_count} or parts
        ranked = sorted(doubled.items(),
                        key=lambda kv: sum(n["pitch"] for n in kv[1]) / len(kv[1]),
                        reverse=True)
        chosen_part_id = ranked[0][0]
        chosen_notes = parts[chosen_part_id]
        chosen_abs = [m.get("start", 0) + n.get("start", 0)
                      for m in measures for n in m.get("notes", [])
                      if not n.get("drum", False) and n.get("part", 0) == chosen_part_id]
        kept_ids = _lower_voice_ids(chosen_notes, chosen_abs)
        chosen = [n for n in chosen_notes if id(n) in kept_ids]
    else:
        filtered = {p: v for p, v in parts.items() if len(v) <= 1.5 * median_count}
        if not filtered:
            filtered = parts
        ranked = sorted(filtered.items(),
                        key=lambda kv: sum(n["pitch"] for n in kv[1]) / len(kv[1]),
                        reverse=True)
        chosen = ranked[0][1]

    chosen = _monophonize(chosen)
    for note in chosen:
        pitches.append(note["pitch"])
        refs.append(note)
    return pitches, refs


def make_snippet(song, measures, transform_name=None):
    snippet = {
        "name": song["name"],
        "metadata": copy.deepcopy(song.get("metadata", {})),
        "measures": copy.deepcopy(measures),
    }
    snippet["metadata"]["original_name"] = song["name"]
    snippet["metadata"]["bar_len"] = len(measures)
    if transform_name:
        snippet["metadata"]["transformation"] = transform_name
    return snippet


def safe_song_id(song, dataset_prefix):
    raw = song.get("name", "unknown")
    stem = Path(raw).stem.replace("/", "_").replace(" ", "_")
    return f"{dataset_prefix}__{stem}"


def process_jsonl(path, bar_len, output_dir, rng, skipped, max_songs=None, n_transforms=3):
    dataset_prefix = Path(path).stem.replace("_processed", "")
    saved = 0
    processed = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if max_songs and saved >= max_songs:
                break
            line = line.strip()
            if not line:
                continue
            song = json.loads(line)
            processed += 1
            # bimmuda: skip _full files and segments beyond _2
            if dataset_prefix == "bimmuda":
                stem = Path(song.get("name", "")).stem
                if stem.endswith("_full"):
                    continue
                seg = stem.rsplit("_", 1)[-1]
                if seg.isdigit() and int(seg) > 2:
                    continue
            measures = song.get("measures", [])
            # skip anacrusis: first measure with notes filling < 50% of its duration
            if measures:
                m0 = measures[0]
                m0_dur = m0.get("dur", 0) or 0
                notes_dur = sum(n.get("dur", 0) for n in m0.get("notes", [])
                                if not n.get("drum", False))
                if m0_dur > 0 and notes_dur < 0.5 * m0_dur:
                    measures = measures[1:]
            song_id = safe_song_id(song, dataset_prefix)

            # per-song RNG seeded purely from song_id — identical across bar lengths
            song_rng = random.Random(hash(song_id) & 0xFFFFFFFF)

            window = pick_window(measures, bar_len, song_rng)
            if window is None:
                skipped["too_short"] += 1
                continue

            pitches, _ = get_pitches_and_refs(window, dataset_prefix)
            if len(pitches) < 2:
                skipped["no_notes"] += 1
                continue

            key_sig = get_key_sig(window[0])
            melody_window = melody_only_measures(window, dataset_prefix)

            # original
            orig = make_snippet(song, melody_window)
            orig_path = os.path.join(output_dir, f"{song_id}_original.json")
            with open(orig_path, "w") as out:
                json.dump(orig, out)

            # transformed versions (n_transforms=0 → all available)
            pool = TRANSFORMS_WITH_KEY if key_sig is not None else TRANSFORMS_NO_KEY
            n = len(pool) if n_transforms == 0 else n_transforms
            used_names = set()
            for t_name in pick_transforms(key_sig, song_rng, n=n):
                new_pitches, actual_name = apply_transform(pitches, key_sig, song_rng, t_name)
                # avoid duplicate output filenames (e.g. pa_tt fallback → sp_pt collision)
                if actual_name in used_names:
                    continue
                used_names.add(actual_name)
                trans = make_snippet(song, melody_window, transform_name=actual_name)
                write_pitches_to_snippet(trans["measures"], new_pitches, dataset_prefix)
                trans_path = os.path.join(output_dir, f"{song_id}_{actual_name}.json")
                with open(trans_path, "w") as out:
                    json.dump(trans, out)

            saved += 1
    return saved


def process_jsonl_sliding(path, bar_len, output_dir, rng, skipped, max_songs=None, step=None):
    """Extract all non-overlapping windows from each song + all transforms per window."""
    dataset_prefix = Path(path).stem.replace("_processed", "")
    saved_songs = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if max_songs and saved_songs >= max_songs:
                break
            line = line.strip()
            if not line:
                continue
            song = json.loads(line)
            if dataset_prefix == "bimmuda":
                stem = Path(song.get("name", "")).stem
                if stem.endswith("_full"):
                    continue
                seg = stem.rsplit("_", 1)[-1]
                if seg.isdigit() and int(seg) > 2:
                    continue
            measures = song.get("measures", [])
            if measures:
                m0 = measures[0]
                m0_dur = m0.get("dur", 0) or 0
                notes_dur = sum(n.get("dur", 0) for n in m0.get("notes", [])
                                if not n.get("drum", False))
                if m0_dur > 0 and notes_dur < 0.5 * m0_dur:
                    measures = measures[1:]
            song_id = safe_song_id(song, dataset_prefix)
            song_rng = random.Random(hash(song_id) & 0xFFFFFFFF)

            windows = all_windows(measures, bar_len, step=step)
            if not windows:
                skipped["too_short"] += 1
                continue

            any_saved = False
            for win_idx, window in enumerate(windows):
                pitches, _ = get_pitches_and_refs(window, dataset_prefix)
                if len(pitches) < 2:
                    skipped["no_notes"] += 1
                    continue

                key_sig = get_key_sig(window[0])
                win_id = f"{song_id}__bar{win_idx:03d}"
                melody_window = melody_only_measures(window, dataset_prefix)

                orig = make_snippet(song, melody_window)
                orig["metadata"]["window_index"] = win_idx
                with open(os.path.join(output_dir, f"{win_id}_original.json"), "w") as out:
                    json.dump(orig, out)

                pool = TRANSFORMS_WITH_KEY if key_sig is not None else TRANSFORMS_NO_KEY
                used_names = set()
                for t_name in pool:
                    new_pitches, actual_name = apply_transform(pitches, key_sig, song_rng, t_name)
                    if actual_name in used_names:
                        continue
                    used_names.add(actual_name)
                    trans = make_snippet(song, melody_window, transform_name=actual_name)
                    trans["metadata"]["window_index"] = win_idx
                    write_pitches_to_snippet(trans["measures"], new_pitches, dataset_prefix)
                    with open(os.path.join(output_dir, f"{win_id}_{actual_name}.json"), "w") as out:
                        json.dump(trans, out)
                any_saved = True

            if any_saved:
                saved_songs += 1
    return saved_songs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True,
                        help="One or more JSONL dataset files")
    parser.add_argument("--output_dir", required=True,
                        help="Output directory (bar_len subdirs created automatically)")
    parser.add_argument("--bar_len", type=int, nargs="+", default=[2, 4],
                        help="Bar window length(s) to generate")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_per_file", type=int, default=None,
                        help="Max songs to process per JSONL file (for large datasets)")
    parser.add_argument("--n_transforms", type=int, default=3,
                        help="Number of transforms per song (0 = all available)")
    parser.add_argument("--sliding", action="store_true",
                        help="Extract all windows per song (all transforms applied)")
    parser.add_argument("--step", type=int, default=None,
                        help="Sliding window step in bars (default: bar_len = non-overlapping)")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    inputs = [os.path.expanduser(p) for p in args.inputs]
    output_base = os.path.expanduser(args.output_dir)

    for bar_len in args.bar_len:
        suffix = f"{bar_len}bar_slide" if args.sliding else f"{bar_len}bar"
        out_dir = os.path.join(output_base, suffix)
        os.makedirs(out_dir, exist_ok=True)
        print(f"\n=== {bar_len}-bar {'(sliding)' if args.sliding else ''} → {out_dir} ===")

        skipped = {"too_short": 0, "no_notes": 0}
        total = 0
        for path in inputs:
            if args.sliding:
                n = process_jsonl_sliding(path, bar_len, out_dir, rng, skipped,
                                          max_songs=args.max_per_file, step=args.step)
            else:
                n = process_jsonl(path, bar_len, out_dir, rng, skipped,
                                  max_songs=args.max_per_file,
                                  n_transforms=args.n_transforms)
            print(f"  {os.path.basename(path)}: {n} songs saved")
            total += n

        print(f"  Total: {total} songs | skipped: {skipped}")


if __name__ == "__main__":
    main()
