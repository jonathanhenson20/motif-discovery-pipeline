#!/usr/bin/env python3
"""
backfill_pattern_map_from_report.py

urpattern_eval.py's report.txt already has everything plot_pattern_map needs
(window_bars, true motif label, cluster assignment) -- this re-parses a saved
report and calls plot_pattern_map directly, without re-running model inference.
Used to backfill runs that completed the (expensive) embedding step but crashed
in a later plotting bug before that bug was fixed.

Usage:
    python backfill_pattern_map_from_report.py \
        --report ~/transformations/analysis_out/pretraining/urpattern_eval/Bach-CelloSuite1-3Courante_4bar_report.txt \
        --piece Bach-CelloSuite1-3Courante --bar_len 4 --label pretrain \
        --output_dir ~/transformations/analysis_out/pretraining/urpattern_eval
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()

import os
import argparse

from urpattern_eval import plot_pattern_map


def parse_report(report_path):
    window_bars, motif_labels, cluster_labels = [], [], []
    with open(report_path) as f:
        lines = f.readlines()
    start = next(i for i, l in enumerate(lines) if l.strip().startswith("Window")) + 2
    for line in lines[start:]:
        parts = line.split()
        if len(parts) != 3:
            continue
        bar, ml, cl = parts
        window_bars.append(int(bar))
        motif_labels.append(-1 if ml == "-" else int(ml))
        cluster_labels.append(int(cl))
    return window_bars, motif_labels, cluster_labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", required=True)
    parser.add_argument("--piece", required=True)
    parser.add_argument("--bar_len", type=int, required=True)
    parser.add_argument("--label", default="pretrain")
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    window_bars, motif_labels, cluster_labels = parse_report(os.path.expanduser(args.report))
    output_dir = os.path.expanduser(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    map_path = os.path.join(output_dir, f"pattern_map_{args.piece}_{args.bar_len}bar_{args.label}.png")
    plot_pattern_map(window_bars, motif_labels, cluster_labels, args.piece, f"{args.bar_len}bar", args.label, map_path)


if __name__ == "__main__":
    main()
