#!/usr/bin/env python3
"""
reconstruct_pattern_map.py

Renders a per-voice "pattern map" PNG from one of urpattern_eval_concatenated.py's
reconstructed reports (Window/OrigPart/OrigTime/TrueMotif/Cluster columns).
Two rows per original voice -- Ground Truth (true motif label) and After CL
(discovered cluster) -- plotted against a SHARED measure axis, since OrigTime
is each row's original (pre-concatenation) absolute time, common across all
voices of a polyphonic piece (see concatenate_parts' voice_shift in
urpattern_eval_concatenated.py: OrigTime = concatenated_time - voice_shift[part],
which recovers the true original absolute time exactly, not an approximation).

Two coloring modes:
  - default: each cluster is colored by its OWN majority true-motif label
    (mirrors how urpattern_eval scores clusters against motifs). A cluster
    with no labeled-window overlap at all is drawn dark gray ("no true-motif
    overlap") rather than silently borrowing a color.
  - --raw-clusters: every distinct cluster id gets its own color, so
    fragmentation that majority-vote coloring can hide (confirmed twice this
    project: a "one solid blob" that was actually 5 clusters, a "2 motifs"
    read that was actually 58 groups) is visible directly.

Usage:
    python reconstruct_pattern_map.py --report .../Bach-Invention1_concatenated_1bar_report.txt \
        --piece Bach-Invention1 --out .../Bach-Invention1_reconstructed_1bar.png
    python reconstruct_pattern_map.py --report ... --piece ... --out ..._RAWCLUSTERS.png --raw-clusters
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import os
import json
import argparse
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

URPATTERN_BASE = _os.path.join(_P.DATA_ROOT, "URPattern-Dataset/Annotated")


def load_measures(piece_name):
    """Only the measure start/dur boundaries are needed here (for mapping
    OrigTime -> measure position), so load the piece's raw JSON directly
    instead of going through urpattern_eval.load_piece -- that function (and
    everything it transitively imports: torch, ramodel -> pandas) is built
    for model inference, not needed for this plotting-only script, and
    pandas' compiled extension fails on the login node's system libstdc++
    without `module load gcc` first (which every sbatch script does, but a
    quick interactive plotting script shouldn't have to)."""
    path = os.path.join(URPATTERN_BASE, piece_name, piece_name + ".json")
    with open(path) as f:
        d = json.load(f)
    return d["measures"]

GT_MOTIF_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#8c564b", "#e377c2"]
UNANNOTATED_COLOR = "#d9d9d9"
NO_OVERLAP_COLOR = "#4d4d4d"
# Ordered for max distinctness from GT_MOTIF_COLORS (blue/red/green/purple/
# brown/pink) AND from each other -- no orange (reads as near-identical to
# GT's red, confirmed hard to tell apart on Debussy-Syrinx) and no muted
# purple/pink close to GT's purple/pink (confirmed hard to read on
# Bach-Invention1's v19 map). Safest/most-distinct colors first, since
# earlier slots get used more often (few clusters).
RAW_CLUSTER_COLORS = ["#08519c", "#eda100", "#4a3aa7", "#17becf",
                      "#666666", "#a6761d", "#b15928", "#e87ba4"]


def parse_report(path):
    with open(path) as f:
        lines = f.readlines()
    start = next(i for i, l in enumerate(lines) if l.strip().startswith("Window")) + 1
    rows = []
    for line in lines[start:]:
        parts = line.split()
        if len(parts) != 5:
            continue
        _tag, part_s, otime_s, tl_s, cl_s = parts
        if part_s == "-" or otime_s == "-":
            continue
        rows.append({
            "part": int(part_s),
            "otime": float(otime_s),
            "true": None if tl_s == "-" else int(tl_s),
            "cluster": int(cl_s),
        })
    return rows


def time_to_barpos(measures, t):
    """0-based fractional measure position for absolute time t, using the
    piece's own (shared, pre-concatenation) measure boundaries."""
    for i, m in enumerate(measures):
        m_start = float(m.get("start", 0))
        m_dur = float(m.get("dur", 4)) or 4.0
        if m_start <= t < m_start + m_dur:
            return i + (t - m_start) / m_dur
    last = measures[-1]
    m_start = float(last.get("start", 0))
    m_dur = float(last.get("dur", 4)) or 4.0
    if t < m_start:
        return 0.0
    return (len(measures) - 1) + max(0.0, t - m_start) / m_dur


def build_spans(rows_for_part, measures):
    """rows sorted by otime -> list of (bar_start, bar_end, true, cluster).
    Each row's span runs until the next row's start (contiguous, matches how
    fixed/boundary windows tile the timeline); the last row gets a nominal
    width equal to the previous gap (or one measure if it's the only row)."""
    rows_for_part = sorted(rows_for_part, key=lambda r: r["otime"])
    spans = []
    for i, r in enumerate(rows_for_part):
        start_t = r["otime"]
        if i + 1 < len(rows_for_part):
            end_t = rows_for_part[i + 1]["otime"]
        else:
            gap = (rows_for_part[i]["otime"] - rows_for_part[i - 1]["otime"]) if i > 0 else 4.0
            end_t = start_t + max(gap, 0.25)
        bar_start = time_to_barpos(measures, start_t)
        bar_end = time_to_barpos(measures, end_t)
        if bar_end <= bar_start:
            bar_end = bar_start + 0.05
        spans.append((bar_start, bar_end, r["true"], r["cluster"]))
    return spans


def cluster_majority_labels(all_rows, min_fraction=0.3):
    """cluster id -> (majority true label, or None if no labeled overlap).

    Fraction is computed over LABELED windows in the cluster only, NOT all
    windows -- an unannotated window isn't evidence a cluster is impure, it's
    just a window nobody hand-labeled. Diluting by unannotated windows
    (the original bug here) meant a cluster could be 100% one motif among
    everything it actually has a label for and still fail a 70% "clear
    match" check just because most of its windows happen to be unannotated
    (confirmed on Bach-Invention1 pretrained's cluster 2: 18/18 labeled
    windows are Motif 1, but only 18/52 of ALL its windows are, since the
    other 34 are unannotated -- that cluster IS cleanly Motif 1)."""
    counts = defaultdict(lambda: defaultdict(int))
    for r in all_rows:
        if r["true"] is not None:
            counts[r["cluster"]][r["true"]] += 1
    majority = {}
    for c, label_counts in counts.items():
        total_labeled = sum(label_counts.values())
        label, n = max(label_counts.items(), key=lambda kv: kv[1])
        majority[c] = label if n / total_labeled >= min_fraction else None
    return majority


def motif_color(label):
    return GT_MOTIF_COLORS[label % len(GT_MOTIF_COLORS)]


def raw_cluster_color(cluster_id, cluster_ids_sorted):
    idx = cluster_ids_sorted.index(cluster_id)
    return RAW_CLUSTER_COLORS[idx % len(RAW_CLUSTER_COLORS)]


def plot_pattern_map(rows, piece_name, measures, out_png, raw_clusters=False, title_suffix="",
                      cl_row_label="After CL"):
    parts = sorted({r["part"] for r in rows})
    by_part = defaultdict(list)
    for r in rows:
        by_part[r["part"]].append(r)

    spans_by_part = {p: build_spans(by_part[p], measures) for p in parts}
    max_bar = max((s[1] for spans in spans_by_part.values() for s in spans), default=len(measures))
    max_bar = max(max_bar, len(measures))

    majority = cluster_majority_labels(rows)
    # Stricter than the 0.3 "plurality" threshold used above/elsewhere in the
    # pipeline -- for --raw-clusters, a cluster only borrows the ground-truth
    # motif's color when it CLEARLY corresponds to that motif (>=70% of its
    # windows), not just plurality. Every other cluster keeps its own
    # distinct raw color, independent per report -- no cross-condition
    # matching/shading (that was confusing and buggy; dropped per user).
    clear_majority = cluster_majority_labels(rows, min_fraction=0.7)
    cluster_ids_sorted = sorted({r["cluster"] for r in rows})

    n_rows = len(parts) * 2
    fig, ax = plt.subplots(figsize=(max(10, max_bar * 0.5), 1.1 * n_rows + 1))

    row_labels = []
    for row_i, p in enumerate(parts):
        gt_y = (len(parts) - 1 - row_i) * 2 + 1
        cl_y = (len(parts) - 1 - row_i) * 2
        row_labels.append((gt_y, f"Voice {p} — Ground Truth"))
        row_labels.append((cl_y, f"Voice {p} — {cl_row_label}"))

        ax.broken_barh([(0, max_bar)], (gt_y, 0.9), facecolors="white",
                        edgecolors="#bbbbbb", hatch="//")
        ax.broken_barh([(0, max_bar)], (cl_y, 0.9), facecolors="white",
                        edgecolors="#bbbbbb", hatch="//")

        for bar_start, bar_end, true_label, cluster in spans_by_part[p]:
            gt_color = UNANNOTATED_COLOR if true_label is None else motif_color(true_label)
            ax.broken_barh([(bar_start, bar_end - bar_start)], (gt_y, 0.9),
                            facecolors=gt_color, edgecolors="white", linewidth=0.3)
            if raw_clusters:
                clear_maj = clear_majority.get(cluster)
                if clear_maj is not None:
                    cl_color = motif_color(clear_maj)
                else:
                    cl_color = raw_cluster_color(cluster, cluster_ids_sorted)
            else:
                maj = majority.get(cluster)
                cl_color = NO_OVERLAP_COLOR if maj is None else motif_color(maj)
            ax.broken_barh([(bar_start, bar_end - bar_start)], (cl_y, 0.9),
                            facecolors=cl_color, edgecolors="white", linewidth=0.3)

    ax.set_xlim(0, max_bar)
    ax.set_ylim(0, n_rows)
    ax.set_yticks([y + 0.45 for y, _ in row_labels])
    ax.set_yticklabels([lbl for _, lbl in row_labels], fontsize=11, fontweight="bold")
    ax.set_xlabel("Measure")
    tick_step = max(1, int(max_bar // 25) + 1)
    ax.set_xticks(range(0, int(max_bar) + 1, tick_step))
    ax.set_xticklabels([str(t + 1) for t in range(0, int(max_bar) + 1, tick_step)])

    title = f"Motif Discovery (reconstructed{', RAW clusters' if raw_clusters else ''}): {piece_name}"
    if title_suffix:
        title += f"  {title_suffix}"
    ax.set_title(title, fontsize=15, fontweight="bold")

    legend_handles = []
    n_true_labels = len({r["true"] for r in rows if r["true"] is not None})
    for lbl in range(n_true_labels):
        legend_handles.append(mpatches.Patch(color=motif_color(lbl), label=f"Motif {lbl}"))
    legend_handles.append(mpatches.Patch(color=UNANNOTATED_COLOR, label="Unannotated"))
    if raw_clusters:
        for c in cluster_ids_sorted:
            clear_maj = clear_majority.get(c)
            if clear_maj is not None:
                continue  # clearly matches a motif -- already covered by the GT legend entries above
            legend_handles.append(mpatches.Patch(color=raw_cluster_color(c, cluster_ids_sorted),
                                                  label=f"Cluster {c}"))
    else:
        legend_handles.append(mpatches.Patch(color=NO_OVERLAP_COLOR,
                                              label="Cluster: no true-motif overlap"))
    legend_handles.append(mpatches.Patch(facecolor="white", edgecolor="#bbbbbb", hatch="//",
                                          label="No window here for this voice"))
    # A fixed axes-fraction offset collides with "Measure" on short (few-row)
    # figures -- the xlabel's OWN offset is roughly fixed in points, but this
    # anchor is in axes-fraction, so it shrinks in real pixels as n_rows (and
    # thus figure height) shrinks. Scale the offset by 1/n_rows so short and
    # tall figures both keep the same real clearance below "Measure".
    legend_y = -0.08 - 0.3 / n_rows
    ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, legend_y),
              ncol=4, fontsize=10, frameon=False)

    fig.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  pattern map written -> {out_png}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", required=True)
    parser.add_argument("--piece", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--raw-clusters", action="store_true")
    parser.add_argument("--title-suffix", default="")
    parser.add_argument("--cl-row-label", default="After CL",
                         help='Row label for the discovered-cluster row, e.g. "Before CL" for a '
                              'pretrained (not-yet-fine-tuned) backbone. Default: "After CL".')
    args = parser.parse_args()

    rows = parse_report(args.report)
    measures = load_measures(args.piece)
    plot_pattern_map(rows, args.piece, measures, args.out,
                      raw_clusters=args.raw_clusters, title_suffix=args.title_suffix,
                      cl_row_label=args.cl_row_label)


if __name__ == "__main__":
    main()
