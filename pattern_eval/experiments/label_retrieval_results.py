#!/usr/bin/env python3
"""Print retrieval_metrics.json runs using the Setting/Pool column naming
from the mentor's reference table (Setting = annotation filter + overlap
policy, Pool = candidate window shape), instead of our own CLI flag names.
Purely a labeling/presentation layer -- doesn't change any numbers.

Usage:
    python label_retrieval_results.py results\retrieval\run1\retrieval_metrics.json results\retrieval\run2\retrieval_metrics.json ...
"""
import argparse
import json
from pathlib import Path

POOL_NAMES = {"old": "Num Notes", "time-window": "Time Win", "part-time-window": "Time Win"}


def setting_name(args):
    excl = bool(args.get("exclude_containing_motifs", False))
    overlap = bool(args.get("allow_overlap", False))
    if excl and overlap:
        return "Exclude containing, allow overlap"
    if excl:
        return "Exclude containing, no overlap"
    if overlap:
        return "Original annotations, allow overlap"
    return "Original annotations, no overlap"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("json_paths", nargs="+")
    ap.add_argument("--metric-scope", choices=["macro", "micro"], default="macro",
                    help="The mentor's table doesn't say which scope it used -- "
                         "macro (mean of per-piece scores) is the more common "
                         "convention and is the default here, but treat this "
                         "as unconfirmed, not a known match.")
    args = ap.parse_args()
    scope = args.metric_scope

    cols = ["Exact P", "Exact R", "Exact F1", "Note P", "Note Cov", "Note F1",
            "Onset P", "Onset Cov", "Onset F1"]
    header = f"{'Run':<22} {'Setting':<38} {'Pool':<10}" + "".join(f"{c:>10}" for c in cols)
    print(header)
    for path in args.json_paths:
        with open(path) as f:
            payload = json.load(f)
        # Identify each run by its output-dir folder name (e.g. "moemb",
        # "patterngraph_v25_stageAB") -- that's exactly the label you already
        # chose via --output_dir, and it's the same regardless of whether the
        # run came from compare_pattern_retrieval_baselines.py (args has
        # "encoder") or evaluate_pattern_retrieval.py (args has "checkpoint"
        # but no "encoder").
        run = Path(path).parent.name
        setting = setting_name(payload["args"])
        for row in payload["summary"]:
            pool = POOL_NAMES.get(row["candidate_pool"], row["candidate_pool"])
            values = [row.get(f"{scope}_exact_precision"), row.get(f"{scope}_exact_recall"),
                      row.get(f"{scope}_exact_f1"), row.get(f"{scope}_note_precision"),
                      row.get(f"{scope}_note_coverage"), row.get(f"{scope}_note_f1"),
                      row.get(f"{scope}_onset_precision"), row.get(f"{scope}_onset_coverage"),
                      row.get(f"{scope}_onset_f1")]
            if values[2] is None:
                continue
            line = f"{run:<22} {setting:<38} {pool:<10}"
            line += "".join(f"{v:>10.4f}" if v is not None else f"{'':>10}" for v in values)
            print(line)


if __name__ == "__main__":
    main()
