#!/usr/bin/env python3
"""
Converts a URPattern piece to the note-CSV + downbeat-CSV pair MoEmb's
extract_events_from_csv expects.

Note CSV columns (only onset/pitch/duration/last-col are actually read --
see MoEmb-main/data_creation/prepare_data/model.py:225 extract_events_from_csv):
    onset,midi_number,morphetic_number,duration,staff_number,measure,type
The last column is the MNID ground-truth label (blank=non-motif, else=motif);
for INFERENCE (not their own accuracy eval) it's irrelevant and left blank.

Downbeat file: model.py:245 supports a plain CSV fallback when the path
doesn't end in .xlsx (one bar-onset time per row, first column) -- confirmed
by reading the source, so no real Excel file is needed.
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import sys, os, csv
# (repo code folders are on sys.path via paths.add_code_paths())
from urpattern_eval import load_piece, _note_lookup
from urpattern_eval_concatenated import concatenate_parts


def piece_to_moemb_csv(piece_name, note_csv_path, downbeat_csv_path):
    piece_dict = load_piece(piece_name)
    concat, *_ = concatenate_parts(piece_dict)
    lookup = _note_lookup(piece_dict)

    rows = []
    for m in concat["measures"]:
        for n in m["notes"]:
            idx = n.get("midi_idx")
            if idx not in lookup:
                continue
            onset, pitch = lookup[idx][:2]  # lookup values are now (onset, pitch, end)
            dur = n.get("dur", 1.0)
            rows.append((onset, int(pitch), dur, m.get("num", 0)))
    rows.sort()

    with open(note_csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["onset", "midi_number", "morphetic_number", "duration",
                    "staff_number", "measure", "type"])
        for onset, pitch, dur, measure in rows:
            w.writerow([onset, pitch, "", dur, 0, measure, "a"])

    # bar-onset times, one per measure, in the SAME concatenated timeline
    bars = sorted({m["start"] for m in concat["measures"]})
    with open(downbeat_csv_path, "w", newline="") as f:
        w = csv.writer(f)
        for b in bars[1:]:              # matches model.py's dbeats=[0.0]+rows convention
            w.writerow([b])

    return len(rows)


if __name__ == "__main__":
    import sys
    piece = sys.argv[1] if len(sys.argv) > 1 else "Bach-Invention1"
    out = sys.argv[2] if len(sys.argv) > 2 else "/tmp/moemb_test"
    os.makedirs(out, exist_ok=True)
    n = piece_to_moemb_csv(piece, f"{out}/{piece}_notes.csv", f"{out}/{piece}_dbeats.csv")
    print(f"wrote {n} notes for {piece} -> {out}/")
