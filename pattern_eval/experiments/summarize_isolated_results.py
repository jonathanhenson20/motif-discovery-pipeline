#!/usr/bin/env python3
"""Same table as summarize_all_results.py, but retrieval numbers come from
the --isolated (single pattern retrieval) runs instead of the default
shared-budget ones. Discovery numbers are identical either way (discovery
has no concept of "isolated" -- only retrieval does), reused from the same
summary.json files.

2026-10-19: compare_pattern_retrieval_baselines.py (M2BERT/MoEmb) now has its
own --isolated flag too (ported from evaluate_pattern_retrieval.py), so most
baseline rows below use real isolated runs, not shared-budget numbers
reused under the isolated label (that was the previous, incorrect state --
every baseline row here used to silently point at the same retrieval_
metrics.json as summarize_all_results.py). "M2BERT after CL" is still
pending: its fine-tuned checkpoint only exists on the laptop (runs_m2bert/
backbone_finetuned.ckpt under the user's local contrastive folder) and
hasn't been uploaded to the cluster, so that row is correctly blank until
it is.

    python summarize_isolated_results.py                    # reads .\results, writes .\results\all_results_summary_isolated.csv
"""
import csv
import json
import os
import sys

METHODS = [
    ("PatternGraph before CL", "discovery/tismir/summary.json", "retrieval/patterngraph_tismir_isolated/retrieval_metrics.json"),
    ("PatternGraph after CL", "discovery/v25/summary.json", "retrieval/patterngraph_v25_isolated/retrieval_metrics.json"),
    ("PatternGraph v28 (time-windows)", "discovery/v28/summary.json", "retrieval/patterngraph_v28_isolated/retrieval_metrics.json"),
    ("PatternGraph weighted, pad crop", "discovery/weighted_padcrop/summary.json", "retrieval/patterngraph_weighted_padcrop_isolated/retrieval_metrics.json"),
    ("PatternGraph relevant datasets, pad crop", "discovery/relevant_padcrop/summary.json", "retrieval/patterngraph_relevant_padcrop_isolated/retrieval_metrics.json"),
    ("M2BERT frozen", "discovery/m2bert_frozen/baseline_m2bert.json", "retrieval/m2bert_frozen_isolated/retrieval_metrics.json"),
    ("M2BERT after CL", "discovery/m2bert_cl/baseline_m2bert.json", "retrieval/m2bert_cl_isolated/retrieval_metrics.json"),
    ("MoEmb frozen", "discovery/moemb/baseline_moemb.json", "retrieval/moemb_isolated/retrieval_metrics.json"),
    ("MoEmb after CL", "discovery/moemb_cl/baseline_moemb.json", "retrieval/moemb_cl_isolated/retrieval_metrics.json"),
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
        if vals[RETRIEVAL_COLS.index("exact_f1")] is None:
            continue
        return [f"{v:.4f}" if v is not None else "" for v in vals]
    return [""] * len(RETRIEVAL_COLS)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "results"
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(root, "all_results_summary_isolated.csv")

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
