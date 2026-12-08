#!/usr/bin/env python3
"""Per-motif breakdown of discovery output, for the Dec 2026 mentor status report.

For every annotated motif in every piece, against each method's
discovery_patterns.json (pattern_dump format: pattern -> occurrences ->
[onset, pitch] points), reports:

  n_occ, median_len       motif size (occurrences, notes per occurrence)
  rec_any                 share of its occurrences matched (cardinality >= THR)
                          by ANY discovered occurrence
  near_any                share matched at >= 0.5 (near misses included)
  best_cluster            discovered pattern recovering the most occurrences
  rec_best                share recovered by that one cluster
  best_size, best_purity  that cluster's occurrence count, and the share of
                          its occurrences that match THIS motif at >= THR
  mean_best_overlap       mean over the motif's occurrences of the best
                          cardinality score any discovered occurrence gets

cardinality(A, B) = |A n B| / max(|A|, |B|), the same score mir_eval's
occurrence_FPR thresholds at 0.75. No model is loaded; only annotations and
the saved discovery files are read.

    python report_case_studies.py --out results/report_case_studies/urp.json \
        --methods raw=results/discovery/rl_h10v10/discovery_patterns.json ...
    python report_case_studies.py --pieces BPS-01 ... --out .../bps.json --methods ...
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import argparse
import json
import os
import statistics
import sys

THR = 0.75


def _key(pt):
    return (round(float(pt[0]), 4), int(round(float(pt[1]))))


def card(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / max(len(a), len(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", required=True, metavar="LABEL=discovery_patterns.json")
    ap.add_argument("--pieces", nargs="*", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import urpattern_eval as U
    from render_pattern_maps import _ref_by_label

    methods = []
    for it in args.methods:
        label, _, path = it.partition("=")
        with open(path) as f:
            methods.append((label, json.load(f)["pieces"]))

    pieces = args.pieces
    if not pieces:
        from qualifying_pieces import QUALIFYING_26
        pieces = list(QUALIFYING_26)

    out = {"thr": THR, "methods": [m for m, _ in methods], "pieces": {}}
    for name in pieces:
        try:
            piece = U.load_piece(name)
            refs = _ref_by_label(piece, name, U)
        except Exception as exc:
            print(f"!!! {name}: {type(exc).__name__}: {exc}", flush=True)
            continue
        ref_sets = {lab: [set(_key(p) for p in occ) for occ in occs] for lab, occs in refs.items()}
        n_notes = len(U._note_lookup(piece))
        rec = {"n_motifs": len(ref_sets), "n_notes": n_notes, "motifs": {}, "methods": {}}
        for lab, occs in ref_sets.items():
            lens = [len(o) for o in occs]
            rec["motifs"][str(lab)] = {"n_occ": len(occs), "median_len": statistics.median(lens),
                                      "min_len": min(lens), "max_len": max(lens)}
        for mlabel, mp in methods:
            est = mp.get(name)
            if est is None:
                continue
            est_sets = [[set(_key(p) for p in occ) for occ in pat] for pat in est]
            per_motif = {}
            for lab, occs in ref_sets.items():
                best_overlaps = []
                per_cluster_hits = [0] * len(est_sets)
                for o in occs:
                    best = 0.0
                    for ci, pat in enumerate(est_sets):
                        cbest = max((card(o, e) for e in pat), default=0.0)
                        if cbest >= THR:
                            per_cluster_hits[ci] += 1
                        best = max(best, cbest)
                    best_overlaps.append(best)
                bc = max(range(len(est_sets)), key=lambda i: per_cluster_hits[i]) if est_sets else None
                if bc is not None and per_cluster_hits[bc] > 0:
                    pat = est_sets[bc]
                    pure = sum(1 for e in pat if max(card(o, e) for o in occs) >= THR) / len(pat)
                    first = sorted(min(p[0] for p in e) for e in pat)
                    best_info = {"best_cluster": bc, "rec_best": per_cluster_hits[bc] / len(occs),
                                 "best_size": len(pat), "best_purity": pure,
                                 "best_onsets": [first[0], first[-1]]}
                else:
                    best_info = {"best_cluster": None, "rec_best": 0.0, "best_size": 0, "best_purity": 0.0}
                per_motif[str(lab)] = {
                    "rec_any": sum(b >= THR for b in best_overlaps) / len(occs),
                    "near_any": sum(b >= 0.5 for b in best_overlaps) / len(occs),
                    "mean_best_overlap": sum(best_overlaps) / len(occs),
                    **best_info,
                }
            sizes = [len(p) for p in est_sets]
            rec["methods"][mlabel] = {"n_patterns": len(est_sets), "n_est_occ": sum(sizes),
                                      "max_cluster": max(sizes, default=0), "motifs": per_motif}
        out["pieces"][name] = rec
        line = [f"{name:<36} motifs={len(ref_sets)}"]
        for mlabel, _ in methods:
            m = rec["methods"].get(mlabel)
            if m:
                r = [v["rec_best"] for v in m["motifs"].values()]
                line.append(f"{mlabel}: pats={m['n_patterns']} occ={m['n_est_occ']} "
                            f"rec_best={sum(r) / max(len(r), 1):.2f}")
        print("  ".join(line), flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
