#!/usr/bin/env python3
"""Convert the BPS-motif dataset (Hsiao et al., ISMIR 2023; 32 first
movements of Beethoven piano sonatas) into our URPattern piece_dict +
_ann.tsv (+ .mid) format, so the existing discovery/retrieval pipeline can
evaluate it unchanged. Converted pieces go into URPATTERN_BASE as "BPS-NN".

Rebuilt 2026-11-13 to read the ORIGINAL repo (github.com/Wiilly07/
Beethoven_motif) instead of MoEmb's re-packaged BPS_motif_clean copy. The
old converter (backup: /gpfs/fs2/scratch/jhenson3/bps_converted_backup_20261113/)
had three problems, and all BPS numbers produced before this rebuild are
affected:
  1. MoEmb's csv_notes_clean_boundary keeps only the 36.6k motif-annotated
     notes (of 126.9k). Pieces were therefore motif notes only.
  2. Occurrences were built as "every note with onset in [start, end)",
     ignoring the annotation track, so overlapping occurrences absorbed each
     other's notes (+7.4k spurious note memberships, +20%).
  3. BPS onsets have the repeats written out, but csv_notes' `measure`
     column is the printed score measure, which restarts at each repeat.
     Notes were placed by that column, so 65% of them got a measure-relative
     start far outside [0, dur). RAModel clamps start to [0, 6] as the
     within-bar position (midi_graph.py), so those position features were
     garbage.

Sources (BPS_ROOT = /gpfs/fs2/scratch/jhenson3/datasets/BPS_motif):
  Beethoven_motif/csv_notes/<id>.csv
      Full note list: onset (crotchet beats, written-out timeline, pickup
      negative), midi_number, morphetic_number, duration, staff_number,
      measure (score measure, NOT used for placement), type. The per-note
      `type` column is NOT used. It holds only one label per note and is
      incomplete compared with motif_midi (piece 25 labels only motif f:
      32 of 1,421 motif notes).
  Beethoven_motif/csv_label/<id>.csv
      One row per occurrence: type letter, start/end, track, ... Gives the
      occurrence list, its order, and the type letter.
  Beethoven_motif/motif_notes/<NN>/<TYPE>-<k>.csv
      Each occurrence's own notes (onset, midi, morphetic, dur, staff,
      measure; no header). <TYPE>-<k> is the k-th row of that type in
      csv_label order (verified: 4944 files = 4944 csv_label rows). This is
      the ground-truth note set per occurrence. It agrees with the
      motif_midi track windows on 4612/4944 occurrences; the rest differ by
      ~1 note at a boundary, where the track window picks up the next
      occurrence's first note.
  dbeats_<src>/<N>/dBeats.xlsx
      Downbeats (crotchet beats, written-out timeline), one per row, from
      the BPS-FH functional-harmony dataset (Chen & Su 2018). dbeats_bpsfh
      is the official copy (github.com/Tsung-Ping/functional-harmony);
      dbeats_moemb is MoEmb's copy, which is byte-identical except for
      pieces 3 and 8. Which one to use per piece is decided by
      validate_measures() (see DBEATS_SOURCE below).

Measure placement: notes are assigned to measures by ONSET (bisect into the
downbeat grid), not by the score-measure column. A pickup measure (num 0) is
added only when notes start before the first downbeat; real measures are
numbered 1.. in performance order (repeats get new numbers). validate_measures()
checks the grid against the score: within each performance measure, the notes
should share one score-measure number.

Duplicate notes (same onset, pitch and staff; 509 in the dataset) are merged,
keeping the longest duration, since a piano key can't sound twice at once.

Pure CSV/xlsx parsing, no torch/ramodel. Safe to run directly (not via sbatch).

Usage:
  python convert_bps_to_urpattern_format.py                 # full pieces (default)
  python convert_bps_to_urpattern_format.py --motif-notes-only
  python convert_bps_to_urpattern_format.py --check-only    # validate, write nothing
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import argparse
import bisect
import csv
import json
import os
from collections import Counter, defaultdict

import openpyxl
import pretty_midi

BPS_ROOT = _os.path.join(_P.DATA_ROOT, "BPS_motif")
REPO = os.path.join(BPS_ROOT, "Beethoven_motif")
NOTES_DIR = os.path.join(REPO, "csv_notes")
LABEL_DIR = os.path.join(REPO, "csv_label")
MOTIF_NOTES_DIR = os.path.join(REPO, "motif_notes")

# Per-piece downbeat source. Default is the official BPS-FH copy; overrides
# are set from validate_measures() results (see the run log in main()).
# Validation run 2026-11-13 (score-measure mismatch, full pieces):
#   piece 3: bpsfh 12.6% (its grid has 298 bars; the piece needs 347) vs moemb 0.13% -> moemb
#   piece 8: the two copies are identical (bpsfh just names the file dbeats.xlsx)
#   every other piece: < 0.4%, except 27 (11.1%), 29 (3.7%), 04 (1.7%) under BOTH sources.
#   Those three are errors in csv_notes' measure column, not in the grid. In 27,
#   staff 1's measure number stops advancing around bar 160 (staff 0 alone:
#   0.00%). In 29/04, every mismatched note sits exactly on a downbeat and is
#   labeled with the previous measure (288/288 and 94/96 notes).
DBEATS_SOURCE = defaultdict(lambda: "bpsfh")
DBEATS_SOURCE.update({3: "moemb"})

EVAL_ROOT = os.environ.get("EVAL_ROOT") or _P.EVAL_ROOT
URPATTERN_BASE = os.path.join(EVAL_ROOT, "dataset/URPattern-Dataset/Annotated")

BPS_IDS = sorted(f[:-4] for f in os.listdir(NOTES_DIR) if f.endswith(".csv"))  # "01-1", ...

EPS = 1e-6
NEAREST_TOL = 0.5  # beats; last-resort onset tolerance when matching motif_notes rows


def qkey(x):
    """Quantise an onset to 1/96 beat so float noise can't break matching."""
    return round(float(x) * 96)


def load_dbeats(piece_num, source):
    path = os.path.join(BPS_ROOT, f"dbeats_{source}", str(piece_num), "dBeats.xlsx")
    wb = openpyxl.load_workbook(path, read_only=True)
    vals = [float(r[0].value) for r in wb.active.iter_rows(max_col=1) if r[0].value is not None]
    wb.close()
    return vals


def load_notes(bps_id):
    """Full note list, duplicates merged, sorted by (onset, pitch, staff)."""
    merged = {}
    n_raw = 0
    with open(os.path.join(NOTES_DIR, f"{bps_id}.csv")) as f:
        for row in csv.DictReader(f):
            n_raw += 1
            n = {"onset": float(row["onset"]), "pitch": int(float(row["midi_number"])),
                 "dur": float(row["duration"]), "part": int(float(row["staff_number"])),
                 "score_measure": int(float(row["measure"]))}
            k = (qkey(n["onset"]), n["pitch"], n["part"])
            if k not in merged or n["dur"] > merged[k]["dur"]:
                merged[k] = n
    notes = sorted(merged.values(), key=lambda n: (n["onset"], n["pitch"], n["part"]))
    return notes, n_raw - len(notes)


def measure_grid(notes, dbeats):
    """Return [(num, start, dur)] covering every note onset.
    Pickup measure (num 0) only if notes precede the first downbeat. The
    grid is extended past the last downbeat (same spacing) until it covers
    the last onset."""
    starts = list(dbeats)
    nums = list(range(1, len(starts) + 1))
    first_onset = min(n["onset"] for n in notes)
    if first_onset < starts[0] - EPS:
        pickup = starts[0] - (starts[1] - starts[0])
        if first_onset < pickup - EPS:
            raise ValueError(f"pickup notes start at {first_onset}, before extrapolated pickup bar {pickup}")
        starts.insert(0, pickup)
        nums.insert(0, 0)
    gap = starts[-1] - starts[-2]
    last_onset = max(n["onset"] for n in notes)
    ends = starts[1:] + [starts[-1] + gap]
    while last_onset >= ends[-1] - EPS:
        starts.append(ends[-1])
        nums.append(nums[-1] + 1)
        ends.append(ends[-1] + gap)
    return [(num, s, e - s) for num, s, e in zip(nums, starts, ends)]


def assign_measures(notes, grid):
    starts = [s for _, s, _ in grid]
    for n in notes:
        n["_m"] = bisect.bisect_right(starts, n["onset"] + EPS) - 1


def validate_measures(notes, grid):
    """Fraction of notes whose score-measure number differs from the
    majority score measure of the performance measure they were placed in.
    A correct downbeat grid gives ~0 (only notes tied across or rounded onto
    a barline disagree)."""
    by_m = defaultdict(Counter)
    for n in notes:
        by_m[n["_m"]][n["score_measure"]] += 1
    bad = sum(sum(c.values()) - c.most_common(1)[0][1] for c in by_m.values())
    return bad / len(notes)


def build_occurrences(bps_id, notes):
    """One (label_int, [note list positions]) per csv_label row, from the
    occurrence's own motif_notes file."""
    piece_num = bps_id.split("-")[0]
    rows = list(csv.DictReader(open(os.path.join(LABEL_DIR, f"{bps_id}.csv"))))
    label_to_int = {t: i for i, t in enumerate(sorted({r["type"] for r in rows}))}

    exact = defaultdict(list)       # (onset, pitch, staff) -> idx
    loose = defaultdict(list)       # (onset, pitch) -> idx
    by_pitch = defaultdict(list)    # pitch -> [(onset, idx)]
    for i, n in enumerate(notes):
        exact[(qkey(n["onset"]), n["pitch"], n["part"])].append(i)
        loose[(qkey(n["onset"]), n["pitch"])].append(i)
        by_pitch[n["pitch"]].append((n["onset"], i))

    stats = Counter()
    occs = []
    seen = Counter()
    for r in rows:
        seen[r["type"]] += 1
        path = os.path.join(MOTIF_NOTES_DIR, piece_num, f"{r['type'].upper()}-{seen[r['type']]}.csv")
        idxs = set()
        for x in csv.reader(open(path)):
            if not x:
                continue
            on, p, staff = float(x[0]), int(float(x[1])), int(float(x[4]))
            hit = exact.get((qkey(on), p, staff)) or loose.get((qkey(on), p))
            if hit:
                stats["exact" if (qkey(on), p, staff) in exact else "other_staff"] += 1
            else:
                cands = [(abs(o - on), i) for o, i in by_pitch.get(p, []) if abs(o - on) <= NEAREST_TOL]
                if cands:
                    hit = [min(cands)[1]]
                    stats["nearest_onset"] += 1
                else:
                    stats["unmatched"] += 1
                    continue
            idxs.add(hit[0])
        if idxs:
            occs.append((label_to_int[r["type"]], sorted(idxs)))
        else:
            stats["empty_occurrences"] += 1
    return occs, stats, len(label_to_int), len(rows)


def write_midi(notes, out_path, beats_per_second=2.0):
    """M2BERT's baseline reads the piece's .mid directly. Fixed 120bpm (M2BERT's
    encoding is bar-relative, so only consistency matters); onsets shifted so the
    earliest note is at t=0 (pickup onsets are negative); one track per staff."""
    shift = -min(0.0, min(n["onset"] for n in notes))
    pm = pretty_midi.PrettyMIDI(initial_tempo=60.0 * beats_per_second)
    tracks = {}
    for n in notes:
        inst = tracks.setdefault(n["part"], pretty_midi.Instrument(program=0, name=f"part{n['part']}"))
        start = (n["onset"] + shift) / beats_per_second
        end = start + max(n["dur"], 1e-3) / beats_per_second
        inst.notes.append(pretty_midi.Note(velocity=80, pitch=n["pitch"], start=start, end=end))
    for part in sorted(tracks):
        pm.instruments.append(tracks[part])
    pm.write(out_path)


def convert_one(bps_id, motif_notes_only, write, out_base):
    piece_num = int(bps_id.split("-")[0])
    piece_name = f"BPS-{piece_num:02d}"
    notes, n_dups = load_notes(bps_id)
    occs, mstats, n_labels, n_rows = build_occurrences(bps_id, notes)

    if motif_notes_only:
        keep = sorted({i for _, idxs in occs for i in idxs})
        remap = {old: new for new, old in enumerate(keep)}
        notes = [notes[i] for i in keep]
        occs = [(lab, [remap[i] for i in idxs]) for lab, idxs in occs]

    src = DBEATS_SOURCE[piece_num]
    grid = measure_grid(notes, load_dbeats(piece_num, src))
    assign_measures(notes, grid)
    mismatch = validate_measures(notes, grid)

    measures = [{"num": num, "start": s, "dur": d, "key_signature": None, "notes": []}
                for num, s, d in grid]
    out_of_bar = 0
    for midi_idx, n in enumerate(notes):
        m = measures[n["_m"]]
        rel = n["onset"] - m["start"]
        out_of_bar += not (-EPS <= rel < m["dur"] - EPS)
        m["notes"].append({"midi_idx": midi_idx, "pitch": n["pitch"], "part": n["part"],
                           "start": rel, "dur": n["dur"]})
    piece_dict = {"name": piece_name, "measures": measures,
                  "parts": max(n["part"] for n in notes) + 1}

    if write:
        out_dir = os.path.join(out_base, piece_name)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, f"{piece_name}.json"), "w") as f:
            json.dump(piece_dict, f)
        with open(os.path.join(out_dir, f"{piece_name}_ann.tsv"), "w") as f:
            for label, idxs in occs:
                f.write(f"{label}\t{','.join(map(str, idxs))}\n")
        write_midi(notes, os.path.join(out_dir, f"{piece_name}.mid"))

    annotated = {i for _, idxs in occs for i in idxs}
    return dict(piece_name=piece_name, dbeats=src, n_notes=len(notes), n_dups_merged=n_dups,
                n_annotated=len(annotated), n_occ=len(occs), n_label_rows=n_rows, n_labels=n_labels,
                n_measures=len(measures), out_of_bar=out_of_bar, score_measure_mismatch=mismatch,
                n_short=sum(n["dur"] < 0.1 for n in notes),
                n_short_annotated=sum(notes[i]["dur"] < 0.1 for i in annotated),
                **{f"match_{k}": v for k, v in mstats.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--motif-notes-only", action="store_true",
                    help="keep only motif-annotated notes (the old MoEmb-copy setting)")
    ap.add_argument("--check-only", action="store_true", help="validate, write nothing")
    ap.add_argument("--dbeats", choices=["bpsfh", "moemb"],
                    help="force one downbeat source for every piece (for comparing sources)")
    ap.add_argument("--out", default=URPATTERN_BASE)
    args = ap.parse_args()
    if args.dbeats:
        DBEATS_SOURCE.default_factory = lambda: args.dbeats
        DBEATS_SOURCE.clear()

    results, tot = [], Counter()
    for bps_id in BPS_IDS:
        try:
            r = convert_one(bps_id, args.motif_notes_only, not args.check_only, args.out)
        except Exception as e:
            print(f"  !!! {bps_id}: {type(e).__name__}: {e}")
            continue
        results.append(r)
        for k, v in r.items():
            if isinstance(v, int) and not isinstance(v, bool):
                tot[k] += v
        flags = []
        if r["out_of_bar"]:
            flags.append(f"OUT_OF_BAR={r['out_of_bar']}")
        if r["score_measure_mismatch"] > 0.01:
            flags.append(f"SCORE_MEASURE_MISMATCH={r['score_measure_mismatch']:.1%}")
        if r.get("match_unmatched"):
            flags.append(f"UNMATCHED={r['match_unmatched']}")
        print(f"  {bps_id} -> {r['piece_name']} [{r['dbeats']}] notes={r['n_notes']:5d} "
              f"annotated={r['n_annotated']:5d} occ={r['n_occ']}/{r['n_label_rows']} "
              f"labels={r['n_labels']:2d} measures={r['n_measures']:3d} "
              f"mismatch={r['score_measure_mismatch']:.2%} "
              f"near={r.get('match_nearest_onset', 0)} {' '.join(flags)}")

    print(f"\n{'checked' if args.check_only else 'converted'} {len(results)}/{len(BPS_IDS)} pieces"
          + ("" if args.check_only else f" into {args.out}")
          + (" [motif notes only]" if args.motif_notes_only else " [full pieces]"))
    print("totals:", {k: v for k, v in tot.items()})


if __name__ == "__main__":
    main()
