#!/usr/bin/env python3
"""
Diagnostic: for ONE piece, print the DP's discovered segments side by side
with the TRUE annotated motif spans (in onset-time terms), to see WHY a
piece scores Occ-F=0.000 despite often having nonzero Est-F (meaning the
right groups of notes ARE being found similar to each other -- Est-F only
requires SOME reasonable match per pattern -- but the actual occurrence
BOUNDARIES are wrong enough that no individual occurrence clears
Occurrence-F's stricter per-occurrence overlap bar).

Usage:
    python dp_debug_one_piece.py Bach-Invention1
    python dp_debug_one_piece.py Bach-Invention1 --penalty 0.3
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import os, sys, argparse
EVAL_ROOT = _P.EVAL_ROOT  # dataset/, checkpoints/, moemb/ -- see paths.py
# (repo code folders are on sys.path via paths.add_code_paths())
# (repo code folders are on sys.path via paths.add_code_paths())
import numpy as np

from urpattern_eval import (
    load_model, load_piece, _note_lookup, load_annotations, auto_threshold, cluster_windows,
)
from dp_boundary_discovery import note_embeddings, em_segment, _KNOWN as DP_KNOWN

CKROOT = os.path.join(EVAL_ROOT, "checkpoints")


def true_motif_spans(piece_dict, ids, lookup, piece_name):
    """Group consecutive (in `ids` time order) notes sharing a true motif
    label into spans, so they're directly comparable to DP segments. A note
    can belong to >1 motif (elided annotations); this takes the FIRST label
    per note for a simple, readable comparison -- not used for scoring."""
    note_to_motif = load_annotations(piece_name)
    spans = []
    cur_label, cur_start = None, None
    for t, mid in enumerate(ids):
        labels = note_to_motif.get(mid, [])
        label = labels[0] if labels else None
        if label != cur_label:
            if cur_label is not None:
                spans.append((cur_start, t, cur_label))
            cur_label, cur_start = label, t
    if cur_label is not None:
        spans.append((cur_start, len(ids), cur_label))
    return [s for s in spans if s[2] is not None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("piece")
    ap.add_argument("--ckpt", default="tismir")
    ap.add_argument("--penalty", type=float, default=0.3)
    args = ap.parse_args()

    ck, ck_cfg = DP_KNOWN[args.ckpt] if args.ckpt in DP_KNOWN else (
        os.path.join(CKROOT, args.ckpt, "backbone_finetuned.ckpt"),
        os.path.join(CKROOT, "tismir", "config.yaml"),
    )
    model = load_model(ck, ck_cfg)

    piece_dict = load_piece(args.piece)
    H, ids, lookup, part_of = note_embeddings(model, piece_dict)
    if H is None:
        print("no usable graph"); return

    sim = H @ H.T
    init_labels = np.array(cluster_windows(sim, auto_threshold(sim)))
    segments, n_iters = em_segment(H, init_labels, part_of, penalty=args.penalty)

    true_spans = true_motif_spans(piece_dict, ids, lookup, args.piece)

    def onset(t):
        return lookup[ids[t]][0]

    print(f"\n=== {args.piece}  (ckpt={args.ckpt}  penalty={args.penalty}  iters={n_iters}) ===")
    print(f"n_notes={len(ids)}  n_dp_segments={len(segments)}  n_true_spans={len(true_spans)}\n")

    print(f"--- TRUE annotated motif spans (first label per note; onset-time) ---")
    for (j, i, label) in true_spans:
        print(f"  motif {label:>3}  notes[{j:4d}:{i:4d}]  onset {onset(j):7.2f} -> {onset(i-1):7.2f}  "
              f"({i-j} notes)")

    n_parts = len(set(part_of))
    print(f"\nn_parts={n_parts}  (part_of values seen: {sorted(set(part_of))})")

    print(f"\n--- DP discovered segments (cluster label; part; onset-time) ---")
    cross_part_count = 0
    for (j, i, label) in segments:
        parts_in_seg = set(part_of[j:i])
        if len(parts_in_seg) > 1:
            cross_part_count += 1
        part_str = str(parts_in_seg.pop()) if len(parts_in_seg) == 1 else f"MIXED{parts_in_seg}"
        # does this segment overlap any true span, and how much?
        best_overlap, best_true = 0, None
        for (tj, ti, tlabel) in true_spans:
            ov = max(0, min(i, ti) - max(j, tj))
            if ov > best_overlap:
                best_overlap, best_true = ov, (tj, ti, tlabel)
        overlap_frac = best_overlap / max(1, i - j)
        flag = "" if overlap_frac > 0.5 else "  <-- POOR OVERLAP" if best_true else "  <-- NO TRUE SPAN OVERLAP AT ALL"
        print(f"  cluster {label:>2}  part {part_str:>6}  notes[{j:4d}:{i:4d}]  onset {onset(j):7.2f} -> {onset(i-1):7.2f}  "
              f"({i-j} notes)  best_overlap_frac={overlap_frac:.2f}{flag}")
    print(f"\ncross_part_segments={cross_part_count}  (should be 0 -- this is the fix's sanity check)")


if __name__ == "__main__":
    main()
