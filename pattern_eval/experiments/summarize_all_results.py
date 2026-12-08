#!/usr/bin/env python3
"""One combined CSV of discovery + retrieval numbers for all 5 methods
(PatternGraph before/after CL, M2BERT frozen/after CL, MoEmb).

Discovery numbers come from each method's aggregate summary JSON:
  results/discovery/tismir/summary.json          (written by discover_ours.py)
  results/discovery/v25/summary.json             (written by discover_ours.py)
  results/discovery/m2bert_frozen/baseline_m2bert.json
  results/discovery/m2bert_cl/baseline_m2bert.json
  results/discovery/moemb/baseline_moemb.json

Retrieval numbers come from each run's retrieval_metrics.json (same schema
label_retrieval_results.py reads), macro scope, part-time-window pool:
  results/retrieval/patterngraph_tismir/retrieval_metrics.json
  results/retrieval/patterngraph_v25_stageAB/retrieval_metrics.json
  results/retrieval/m2bert_frozen/retrieval_metrics.json
  results/retrieval/m2bert_cl/retrieval_metrics.json
  results/retrieval/moemb/retrieval_metrics.json

Any file that's missing is skipped with a note -- the CSV still gets
written with whatever's available, blank cells for the rest.

    python summarize_all_results.py                    # reads .\results, writes .\results\all_results_summary.csv
    python summarize_all_results.py D:\results out.csv
"""
import csv
import json
import os
import sys

METHODS = [
    # Trimmed 2026-10-19 to the 5 most informative PatternGraph variants:
    # the two baselines (tismir/v25) plus the three genuine standouts, each
    # best on a different metric -- v28 (best Hard/Onset F1), weighted_padcrop
    # (best Exact F1), relevant_padcrop (best discovery Occ-F). The other 10
    # variants (notewin_v2, timewin_v2, pad1beat, pad1bar, weighted_nopad/
    # padreal, relevant_nopad/padreal, padcrop_isolated/frac025) are all
    # close-to-indistinguishable from these five -- see
    # results/all_results_summary_FULL15.csv (if kept) for the complete set.
    ("PatternGraph before CL", "discovery/tismir/summary.json", "retrieval/patterngraph_tismir/retrieval_metrics.json"),
    ("PatternGraph after CL", "discovery/v25/summary.json", "retrieval/patterngraph_v25_stageAB/retrieval_metrics.json"),
    ("PatternGraph v28 (time-windows)", "discovery/v28/summary.json", "retrieval/patterngraph_v28/retrieval_metrics.json"),
    ("PatternGraph weighted, pad crop", "discovery/weighted_padcrop/summary.json", "retrieval/patterngraph_weighted_padcrop/retrieval_metrics.json"),
    ("PatternGraph relevant datasets, pad crop", "discovery/relevant_padcrop/summary.json", "retrieval/patterngraph_relevant_padcrop/retrieval_metrics.json"),
    ("M2BERT frozen", "discovery/m2bert_frozen/baseline_m2bert.json", "retrieval/m2bert_frozen/retrieval_metrics.json"),
    ("M2BERT after CL", "discovery/m2bert_cl/baseline_m2bert.json", "retrieval/m2bert_cl/retrieval_metrics.json"),
    ("MoEmb frozen", "discovery/moemb/baseline_moemb.json", "retrieval/moemb/retrieval_metrics.json"),
    ("MoEmb after CL", "discovery/moemb_cl/baseline_moemb.json", "retrieval/moemb_cl/retrieval_metrics.json"),
]
POOL = "part-time-window"
SCOPE = "macro"
RETRIEVAL_COLS = ["precision", "recall", "f1", "exact_precision", "exact_recall", "exact_f1",
                  "note_precision", "note_coverage", "note_f1", "onset_precision", "onset_coverage",
                  "onset_f1"]
HEADER = ["Method", "Disc Est-F", "Disc Occ-F", "Disc 3L-F", "Disc Occ>0",
          "Ret Hard P", "Ret Hard R", "Ret Hard F1",
          "Ret Exact P", "Ret Exact R", "Ret Exact F1", "Ret Note P", "Ret Note Cov",
          "Ret Note F1", "Ret Onset P", "Ret Onset Cov", "Ret Onset F1"]


def _load(root, rel):
    path = os.path.join(root, *rel.split("/"))
    if not os.path.exists(path):
        print(f"  missing, skipped: {path}")
        return None
    with open(path) as f:
        return json.load(f)


def discovery_row(payload):
    if payload is None:
        return ["", "", "", ""]
    occ_gt0 = f"{payload['nonzero']}/{payload['n']}" if "nonzero" in payload else ""
    return [f"{payload['est']:.3f}", f"{payload['occ']:.3f}", f"{payload['tl']:.3f}", occ_gt0]


def retrieval_row(payload):
    if payload is None:
        return [""] * len(RETRIEVAL_COLS)
    for row in payload.get("summary", []):
        if row.get("candidate_pool") != POOL:
            continue
        vals = [row.get(f"{SCOPE}_{c}") for c in RETRIEVAL_COLS]
        if vals[RETRIEVAL_COLS.index("exact_f1")] is None:   # exact_f1 missing -- not a usable row
            continue
        return [f"{v:.4f}" if v is not None else "" for v in vals]
    return [""] * len(RETRIEVAL_COLS)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "results"
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(root, "all_results_summary.csv")

    rows = []
    for label, disc_rel, ret_rel in METHODS:
        disc = _load(root, disc_rel)
        ret = _load(root, ret_rel)
        rows.append([label] + discovery_row(disc) + retrieval_row(ret))

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)
    print(f"\nwrote {out}\n")

    widths = [max(len(HEADER[i]), *(len(r[i]) for r in rows)) for i in range(len(HEADER))]
    print("  ".join(h.ljust(w) for h, w in zip(HEADER, widths)))
    for r in rows:
        print("  ".join(c.ljust(w) for c, w in zip(r, widths)))


if __name__ == "__main__":
    main()
