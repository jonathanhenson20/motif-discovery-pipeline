#!/usr/bin/env python3
"""
parse_urpattern_reports.py

Walks a directory of urpattern_eval.py '*_report.txt' files and extracts,
per (piece, label): Gap +/- bootstrap SE, ARI, and macro (per-true-motif)
precision/recall/F1 -- the summary lines each [label] block already writes,
so no re-running the model is needed. Pairwise precision/recall/F1 is
intentionally NOT extracted here (project convention going forward: macro
F1 only, not pairwise).

Usage:
    python parse_urpattern_reports.py --dir DIR --label LABEL --out-csv OUT.csv [--append]
"""
import os
import re
import csv
import argparse

GAP_RE = re.compile(r"Gap:\s*([+-]?[\d.]+)\s*±\s*([\d.]+)")
ARI_RE = re.compile(r"ARI \(clusters vs true motifs\):\s*([+-]?[\d.]+)")
MACRO_RE = re.compile(
    r"Macro \(per-true-motif\) precision=([\d.]+)\s*recall=([\d.]+)\s*F1=([\d.]+)"
)
INTRA_RE = re.compile(r"Intra-motif sim:\s*([+-]?[\d.]+)")
INTER_RE = re.compile(r"Inter-motif sim:\s*([+-]?[\d.]+)")


def parse_report(path, label):
    with open(path) as f:
        text = f.read()
    block_re = re.compile(rf"\[{re.escape(label)}\]\n(.*?)(?=\n\[|\Z)", re.DOTALL)
    m = block_re.search(text)
    if not m:
        return None
    block = m.group(1)

    row = {"gap": None, "gap_se": None, "ari": None,
           "macro_precision": None, "macro_recall": None, "macro_f1": None,
           "intra": None, "inter": None}

    gm = GAP_RE.search(block)
    if gm:
        row["gap"], row["gap_se"] = float(gm.group(1)), float(gm.group(2))
    am = ARI_RE.search(block)
    if am:
        row["ari"] = float(am.group(1))
    mm = MACRO_RE.search(block)
    if mm:
        row["macro_precision"], row["macro_recall"], row["macro_f1"] = \
            float(mm.group(1)), float(mm.group(2)), float(mm.group(3))
    im = INTRA_RE.search(block)
    if im:
        row["intra"] = float(im.group(1))
    nm = INTER_RE.search(block)
    if nm:
        row["inter"] = float(nm.group(1))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="Directory containing *_report.txt files")
    ap.add_argument("--label", required=True, help="[label] block to extract, e.g. pretrain_dpitch or v19+attnpool")
    ap.add_argument("--pattern", default="_1.0beat_report.txt", help="Report filename suffix")
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()

    rows = []
    for fn in sorted(os.listdir(args.dir)):
        if not fn.endswith(args.pattern):
            continue
        piece = fn[: -len(args.pattern)]
        path = os.path.join(args.dir, fn)
        parsed = parse_report(path, args.label)
        if parsed is None:
            print(f"  SKIP {piece}: no [{args.label}] block found")
            continue
        parsed["piece"] = piece
        parsed["label"] = args.label
        rows.append(parsed)
        print(f"  {piece:<40} gap={parsed['gap']}  ari={parsed['ari']}  macro_f1={parsed['macro_f1']}")

    fieldnames = ["piece", "label", "gap", "gap_se", "ari",
                  "macro_precision", "macro_recall", "macro_f1", "intra", "inter"]
    mode = "a" if args.append and os.path.exists(args.out_csv) else "w"
    write_header = not (mode == "a")
    with open(args.out_csv, mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for r in rows:
            writer.writerow(r)
    print(f"\n{len(rows)} rows -> {args.out_csv}")


if __name__ == "__main__":
    main()
