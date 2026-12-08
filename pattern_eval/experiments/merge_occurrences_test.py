#!/usr/bin/env python3
"""
Does Occ-F recover if consecutive same-cluster windows are merged into ONE
occurrence instead of being emitted as separate one-window occurrences?

Motivation: discovered_patterns_for_mir_eval emits one occurrence PER WINDOW.
mir_eval.pattern.occurrence_FPR thresholds at 0.75 cardinality overlap, so a
1-beat window can never match a multi-beat annotated occurrence -- Occ-F is
capped near zero regardless of clustering quality. Evidence: haydn-op77n1-03
has ARI 1.000 (perfect clustering) and Occ-F 0.000.

Reuses the EXISTING cluster labels parsed out of the per-piece reports, so no
model inference is needed. Rebuilds the windows with the same code path the
reports used and aligns by index.

Variants:
  per_window      current behaviour (SANITY CHECK -- should reproduce report Occ-F)
  merge_runs      maximal runs of adjacent same-cluster windows -> one occurrence
  merge_runs_part as above but never merge across an OrigPart (voice) boundary
  merge_gap1      as merge_runs but tolerates a single differing window inside a run
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import sys, os, re, json, glob
from collections import defaultdict
import numpy as np

# (repo code folders are on sys.path via paths.add_code_paths())
from urpattern_eval import (
    load_piece, load_annotations, _note_lookup, true_patterns_for_mir_eval,
    make_beat_windows_meter_aware,
)
from urpattern_eval_concatenated import (
    concatenate_parts, make_beat_windows_min_notes, PIECE_DENOMINATOR,
)
from qualifying_pieces import QUALIFYING_26
import mir_eval.pattern as mp

REPORT_DIR = _os.path.join(_P.ANALYSIS_OUT, "pattern_recognition/clustering_algorithm_comparison_26pieces/fixed")
CKPT = os.environ.get("MERGE_CKPT", "pretrain")
BEAT_LEN, MIN_NOTES = 1.0, 1


def parse_report(piece):
    """(cluster_labels, orig_parts) in window order, from the report table."""
    path = os.path.join(REPORT_DIR, f"{piece}_{CKPT}_1.0beat_report.txt")
    if not os.path.exists(path):
        return None, None
    labels, parts, in_table = [], [], False
    for line in open(path):
        if re.search(r"Window\s+OrigPart\s+OrigTime\s+TrueMotif\s+Cluster", line):
            in_table = True
            continue
        if in_table:
            f = line.split()
            if len(f) != 5:
                continue
            parts.append(f[1])
            labels.append(int(f[4]))
    return labels, parts


def build_windows(piece):
    piece_dict = load_piece(piece)
    concat_dict, _p, _np_, _s = concatenate_parts(piece_dict)
    denom = PIECE_DENOMINATOR.get(piece, 4)
    if denom != 4:
        w = make_beat_windows_meter_aware(
            concat_dict, denominator=denom, beats_per_window=BEAT_LEN,
            windower=make_beat_windows_min_notes, min_notes=MIN_NOTES)
    else:
        w = make_beat_windows_min_notes(concat_dict, beat_len=BEAT_LEN, min_notes=MIN_NOTES)
    return piece_dict, [s for _, s in w]


def _idx_set(snips):
    return {n["midi_idx"] for s in snips for m in s["measures"] for n in m["notes"]}


def patterns(piece_dict, snippets, labels, parts, mode):
    lookup = _note_lookup(piece_dict)
    by_cluster = defaultdict(list)
    n = len(snippets)

    def emit(cid, snips):
        occ = sorted(lookup[i] for i in _idx_set(snips) if i in lookup)
        if occ:
            by_cluster[cid].append(occ)

    if mode == "per_window":
        for s, c in zip(snippets, labels):
            emit(c, [s])
        return list(by_cluster.values())

    i = 0
    while i < n:
        j = i
        while j + 1 < n:
            same = labels[j + 1] == labels[i]
            part_ok = (mode != "merge_runs_part") or (parts[j + 1] == parts[i])
            if same and part_ok:
                j += 1
            elif (mode == "merge_gap1" and j + 2 < n and labels[j + 2] == labels[i]):
                j += 2  # tolerate one odd window inside the run
            else:
                break
        emit(labels[i], snippets[i:j + 1])
        i = j + 1
    return list(by_cluster.values())


def score(ref, est):
    if not ref or not est:
        return None
    e = mp.establishment_FPR(ref, est)[0]
    o = mp.occurrence_FPR(ref, est)[0]
    t = mp.three_layer_FPR(ref, est)[0]
    return (e, o, t)


MODES = ["per_window", "merge_runs", "merge_runs_part", "merge_gap1"]


def main():
    pieces = sys.argv[1:] or QUALIFYING_26
    results = {}
    for p in pieces:
        labels, parts = parse_report(p)
        if not labels:
            print(f"  no report for {p}"); continue
        try:
            piece_dict, snippets = build_windows(p)
        except Exception as e:
            print(f"  !!! {p}: {e}"); continue
        if len(snippets) != len(labels):
            print(f"  !!! {p}: window mismatch (rebuilt {len(snippets)} vs report {len(labels)}) -- SKIP")
            continue
        ref = true_patterns_for_mir_eval(piece_dict, p)
        r = {}
        for m in MODES:
            r[m] = score(ref, patterns(piece_dict, snippets, labels, parts, m))
        results[p] = r
        line = f"{p:38s}"
        for m in MODES:
            line += f"  {m}:Occ={r[m][1]:.3f}" if r[m] else f"  {m}:n/a"
        print(line)

    if results:
        print(f"\n{'='*78}\nMEAN over {len(results)} pieces\n{'='*78}")
        print(f"{'mode':18s} {'Est-F':>7} {'Occ-F':>7} {'3L-F':>7}   {'#Occ>0':>7}")
        for m in MODES:
            v = [r[m] for r in results.values() if r[m]]
            if v:
                a = np.mean(v, axis=0)
                nz = sum(1 for x in v if x[1] > 0)
                print(f"{m:18s} {a[0]:7.3f} {a[1]:7.3f} {a[2]:7.3f}   {nz:4d}/{len(v)}")
    out = os.path.join(os.environ.get("MERGE_OUT_DIR", os.getcwd()),
                       f"merge_occurrences_{CKPT}.json")
    json.dump(results, open(out, "w"), indent=2)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
