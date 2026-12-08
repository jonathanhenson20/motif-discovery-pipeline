#!/usr/bin/env python3
"""
WINDOW OVERLAP DIAGNOSTIC (2026-12-01): do the windows the current discovery
pipeline outputs overlap the annotated motif occurrences at all, and by how
much?

Reads the SAVED discovery outputs (discovery_patterns.json from
discover_ours.py / baseline_moemb.py -- mir_eval format: pattern -> occurrence
-> [(onset, pitch), ...]) and the ground-truth _ann.tsv occurrences, mapped to
the same (onset, pitch) tuples via urpattern_eval._note_lookup (the same
mapping mir_eval scoring uses). No model, no re-clustering.

Overlap of a discovered occurrence D with a true occurrence G is mir_eval's
cardinality score |D & G| / max(|D|, |G|); Occ-F only credits >= 0.75.

Reported per method:
  discovered side   share of discovered occurrences whose BEST true match is
                    none (0 shared notes) / weak (<0.5) / partial (0.5-0.75)
                    / match (>=0.75); mean fraction of a window's notes that
                    are annotated motif notes, vs the piece's base rate.
  true side         same bins for each true occurrence's best discovered
                    match (does ANY output window land on it?).
  grouping          of the windows that DO match (>=0.75), how pure is their
                    cluster -- share of the cluster's matched windows that
                    share the cluster's majority true label -- and what share
                    of each cluster is matched windows at all.
  coverage          share of the piece's notes inside some output window
                    (1.0 = the pipeline keeps every window).

Env: WO_METHODS = comma list of "<label>=<path to discovery_patterns.json>"
     (default: rl_h10v10, weighted_padcrop_hier, MoEmb on URPattern + BPS),
     EVAL_ROOT, WO_OUT_DIR.
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import os, sys, json
from collections import defaultdict, Counter

EVAL_ROOT = os.environ.setdefault("EVAL_ROOT", _P.EVAL_ROOT)
# (repo code folders are on sys.path via paths.add_code_paths())
from urpattern_eval import load_piece, load_annotation_occurrences, _note_lookup

R = os.path.join(EVAL_ROOT, "code/results")
DEFAULT = [
    ("URP rl_h10v10 (5-note, Otsu)", f"{R}/discovery/rl_h10v10/discovery_patterns.json"),
    ("URP rl_h10v10_weighted_padcrop_hier", f"{R}/discovery/rl_h10v10_weighted_padcrop_hier/discovery_patterns.json"),
    ("URP MoEmb frozen (own spans)", f"{R}/discovery/moemb/discovery_patterns.json"),
    ("BPS rl_h10v10 (5-note, Otsu)", f"{R}/discovery_bps/rl_h10v10/discovery_patterns.json"),
    ("BPS rl_h10v10_weighted_padcrop_hier", f"{R}/discovery_bps/rl_h10v10_weighted_padcrop_hier/discovery_patterns.json"),
    ("BPS-01..07 MoEmb frozen (own spans)", f"{R}/discovery_bps_fold0/moemb/discovery_patterns.json"),
]
METHODS = ([tuple(x.split("=", 1)) for x in os.environ["WO_METHODS"].split(",")]
           if os.environ.get("WO_METHODS") else DEFAULT)
BINS = [("none", 0.0, 1e-12), ("weak <0.5", 1e-12, 0.5), ("partial 0.5-0.75", 0.5, 0.75), ("match >=0.75", 0.75, 1.01)]


def bin_of(s):
    for name, lo, hi in BINS:
        if lo <= s < hi:
            return name
    return BINS[-1][0]


def card(a, b):
    return len(a & b) / max(len(a), len(b))


def run_piece(piece, patterns):
    pd = load_piece(piece)
    lookup = _note_lookup(pd)
    all_notes = set(lookup.values())
    true = [(lab, frozenset(lookup[i] for i in occ if i in lookup))
            for lab, occ in load_annotation_occurrences(piece)]
    true = [(l, o) for l, o in true if o]
    if not true:
        return None
    annotated = set().union(*(o for _, o in true))
    disc = [(k, frozenset(tuple(map(float, n)) for n in occ))
            for k, pat in enumerate(patterns) for occ in pat if occ]
    # index true occurrences by note for fast candidate lookup
    by_note = defaultdict(list)
    for j, (_, o) in enumerate(true):
        for n in o:
            by_note[n].append(j)
    out = {"disc_bins": Counter(), "true_bins": Counter(), "frac_annot": [],
           "base_rate": len(annotated) / max(1, len(all_notes)),
           "coverage": len(set().union(*(d for _, d in disc)) & all_notes) / max(1, len(all_notes)) if disc else 0.0,
           "n_disc": len(disc), "n_true": len(true), "n_patterns": len(patterns)}
    best_true = [0.0] * len(true)
    cl_matched = defaultdict(list)          # cluster -> labels of matched windows
    cl_size = Counter(k for k, _ in disc)
    for k, d in disc:
        cands = {j for n in d for j in by_note.get(n, ())}
        best, best_lab = 0.0, None
        for j in cands:
            s = card(d, true[j][1])
            if s > best:
                best, best_lab = s, true[j][0]
            if s > best_true[j]:
                best_true[j] = s
        out["disc_bins"][bin_of(best)] += 1
        out["frac_annot"].append(len(d & annotated) / len(d))
        if best >= 0.75:
            cl_matched[k].append(best_lab)
    for s in best_true:
        out["true_bins"][bin_of(s)] += 1
    pur, share = [], []
    for k, labs in cl_matched.items():
        pur.append(Counter(labs).most_common(1)[0][1] / len(labs))
    for k, n in cl_size.items():
        share.append(len(cl_matched.get(k, [])) / n)
    out["purity_matched"] = pur
    out["matched_share_of_cluster"] = share
    return out


def main():
    results = {}
    for label, path in METHODS:
        if not os.path.exists(path):
            print(f"!!! missing {path}", flush=True)
            continue
        pieces = json.load(open(path))["pieces"]
        agg = {"disc_bins": Counter(), "true_bins": Counter(), "frac_annot": [], "base_rate": [],
               "coverage": [], "purity": [], "share": [], "n_disc": 0, "n_true": 0, "n_patterns": [], "pieces": 0}
        for piece, pats in pieces.items():
            try:
                r = run_piece(piece, pats)
            except Exception as e:
                print(f"    !!! {label} {piece}: {type(e).__name__}: {e}", flush=True)
                continue
            if r is None:
                continue
            agg["pieces"] += 1
            agg["disc_bins"].update(r["disc_bins"]); agg["true_bins"].update(r["true_bins"])
            agg["frac_annot"] += r["frac_annot"]; agg["base_rate"].append(r["base_rate"])
            agg["coverage"].append(r["coverage"]); agg["purity"] += r["purity_matched"]
            agg["share"] += r["matched_share_of_cluster"]; agg["n_disc"] += r["n_disc"]
            agg["n_true"] += r["n_true"]; agg["n_patterns"].append(r["n_patterns"])
        mean = lambda v: sum(v) / len(v) if v else float("nan")
        res = {
            "pieces": agg["pieces"], "n_disc_occ": agg["n_disc"], "n_true_occ": agg["n_true"],
            "patterns_per_piece": mean(agg["n_patterns"]),
            "coverage_of_piece": mean(agg["coverage"]),
            "disc_bins": {b: agg["disc_bins"][b] / max(1, agg["n_disc"]) for b, *_ in BINS},
            "true_bins": {b: agg["true_bins"][b] / max(1, agg["n_true"]) for b, *_ in BINS},
            "window_frac_annotated": mean(agg["frac_annot"]),
            "piece_base_rate_annotated": mean(agg["base_rate"]),
            "matched_cluster_purity": mean(agg["purity"]),
            "matched_share_of_cluster": mean(agg["share"]),
        }
        results[label] = res
        print(f"\n=== {label}  ({res['pieces']} pieces, {res['n_disc_occ']} output windows, "
              f"{res['n_true_occ']} true occurrences, {res['patterns_per_piece']:.1f} patterns/piece)", flush=True)
        print(f"  output windows cover {res['coverage_of_piece']:.0%} of the piece's notes")
        print("  each OUTPUT window's best true match: " +
              "  ".join(f"{b} {v:.0%}" for b, v in res["disc_bins"].items()))
        print("  each TRUE occurrence's best window:   " +
              "  ".join(f"{b} {v:.0%}" for b, v in res["true_bins"].items()))
        print(f"  notes in an output window that are motif notes: {res['window_frac_annotated']:.0%} "
              f"(piece base rate {res['piece_base_rate_annotated']:.0%})")
        print(f"  matched windows: cluster purity {res['matched_cluster_purity']:.0%}, "
              f"they are {res['matched_share_of_cluster']:.0%} of their cluster")
    out_dir = os.environ.get("WO_OUT_DIR", os.getcwd())
    os.makedirs(out_dir, exist_ok=True)
    json.dump(results, open(os.path.join(out_dir, "window_overlap.json"), "w"), indent=2)
    print(f"\nwrote {out_dir}/window_overlap.json")


if __name__ == "__main__":
    main()
