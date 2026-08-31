#!/usr/bin/env python3
"""
plot_pattern_map_3row.py

Rebuilds the poster's pattern_map_horizontal_debussy_3row.png for a
single-voice piece (default: Debussy-Syrinx) with three stacked rows --
Ground Truth, Before CL (pretrain clusters), After CL (fine-tuned
clusters) -- reading directly from urpattern_eval.py's own report .txt
files (the "Window  TrueMotif  Cluster" table each [label] block ends
with), no re-running the model needed since those reports already exist.

Coloring scheme (revised): a cluster that CLEARLY corresponds to one real
motif (>=70% of its labeled windows) is colored with a SHADE of that
motif's own color rather than either (a) an arbitrary raw color unrelated
to Ground Truth, or (b) the motif's exact solid color -- (a) made
Before/After/GT hard to visually cross-reference; (b) (tried first, see
git history) made distinct clusters that happen to share a dominant motif
look IDENTICAL, hiding real fragmentation/boundary differences between
Before-CL and After-CL even when their aggregate metrics clearly differ
(confirmed on Debussy-Syrinx: ARI 0.545 pretrain vs 0.712 v3 -- a real
difference solid-color majority-vote coloring was papering over). Clusters
with no clear motif match keep their own distinct raw color, as before.

Usage:
    python plot_pattern_map_3row.py \
        --pretrain-report .../pretraining_dpitch/.../Debussy-Syrinx_1.0beat_report.txt \
        --cl-report .../contrastive_dpitch_v19/urpattern_eval/Debussy-Syrinx_1.0beat_report.txt \
        --piece Debussy-Syrinx \
        --cl-row-label "After CL (v3)" \
        --out .../pattern_map_horizontal_debussy_3row.png
"""
import re
import json
import colorsys
import argparse
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from reconstruct_pattern_map import (
    load_measures, time_to_barpos, motif_color, raw_cluster_color,
    cluster_majority_labels, GT_MOTIF_COLORS, UNANNOTATED_COLOR, RAW_CLUSTER_COLORS,
)

WINDOW_RE = re.compile(r"^\s*t?([\-0-9.]+)\s+(\-|\d+)\s+(\d+)\s*$")


def _hex_to_rgb01(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def _rgb01_to_hex(rgb):
    return "#%02x%02x%02x" % tuple(max(0, min(255, round(c * 255))) for c in rgb)


def shade_variants(base_hex, n):
    """n lightness variants of base_hex, one hue held fixed (sequential
    ramp, per this project's ramp convention) -- distinguishes clusters
    that share a dominant motif without inventing an unrelated hue."""
    if n <= 1:
        return [base_hex]
    r, g, b = _hex_to_rgb01(base_hex)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    lo, hi = max(0.20, l - 0.22), min(0.82, l + 0.28)
    out = []
    for i in range(n):
        t = i / (n - 1)
        li = lo + t * (hi - lo)
        rr, gg, bb = colorsys.hls_to_rgb(h, li, s)
        out.append(_rgb01_to_hex((rr, gg, bb)))
    return out


def assign_motif_shades(clear_map, rows):
    """cluster_id -> shaded hex, for every cluster with a clear (>=0.7)
    motif match. Within each motif, the LARGEST cluster (most windows) is
    the motif's main representative and gets the motif's own EXACT color
    (matches Ground Truth directly, no shading); any other, smaller
    cluster(s) also matching that motif get a distinguishing shade, so
    fragmentation is still visible without the main cluster looking
    slightly "off" from Ground Truth."""
    sizes = defaultdict(int)
    for r in rows:
        sizes[r["cluster"]] += 1
    by_motif = defaultdict(list)
    for c, m in clear_map.items():
        if m is not None:
            by_motif[m].append(c)
    shade_for_cluster = {}
    for m, cs in by_motif.items():
        cs_sorted = sorted(cs, key=lambda c: (-sizes[c], c))
        base = motif_color(m)
        variants = shade_variants(base, len(cs_sorted))
        shade_for_cluster[cs_sorted[0]] = base
        for c, shade in zip(cs_sorted[1:], variants[1:]):
            shade_for_cluster[c] = shade
    return shade_for_cluster


def parse_single_report(path, label):
    """Return list of (time, true_or_None, cluster) for report block [label],
    reading its trailing 'Window  TrueMotif  Cluster' table."""
    with open(path) as f:
        lines = f.readlines()
    start = next(i for i, l in enumerate(lines) if l.strip() == f"[{label}]")
    table_start = next(i for i in range(start, len(lines))
                        if lines[i].strip().startswith("Window"))
    rows = []
    for line in lines[table_start + 1:]:
        if not line.strip():
            if rows:
                break
            continue
        m = WINDOW_RE.match(line)
        if not m:
            continue
        t_str, true_str, cl_str = m.groups()
        rows.append({
            "time": float(t_str),
            "true": None if true_str == "-" else int(true_str),
            "cluster": int(cl_str),
        })
    return rows


def build_spans(rows, measures):
    rows = sorted(rows, key=lambda r: r["time"])
    spans = []
    for i, r in enumerate(rows):
        start_t = r["time"]
        end_t = rows[i + 1]["time"] if i + 1 < len(rows) else \
            start_t + (rows[i]["time"] - rows[i - 1]["time"] if i > 0 else 4.0)
        bar_start = time_to_barpos(measures, start_t)
        bar_end = time_to_barpos(measures, end_t)
        if bar_end <= bar_start:
            bar_end = bar_start + 0.05
        spans.append((bar_start, bar_end, r["true"], r["cluster"]))
    return spans


def plot_3row(gt_true_spans, before_rows, after_rows, before_spans, after_spans,
              piece_name, max_bar, before_label, after_label, out_png):
    n_rows = 3
    bar_height = 0.9
    slot_height = 1.4  # extra room above each bar for its label
    fig, ax = plt.subplots(figsize=(max(10, max_bar * 0.5), 1.5 * n_rows + 1))

    row_defs = [
        (2 * slot_height, "Ground Truth", gt_true_spans, False, None),
        (1 * slot_height, before_label, before_spans, True, before_rows),
        (0 * slot_height, after_label, after_spans, True, after_rows),
    ]

    # A cluster that CLEARLY corresponds to one real motif (>=70% of its
    # labeled windows, same threshold reconstruct_pattern_map.py uses)
    # borrows that motif's own color instead of an arbitrary raw one -- this
    # is what makes Before-CL, After-CL, and Ground Truth line up visually
    # whenever they actually agree, rather than every row using an
    # independent, uncorrelated palette. Only clusters with NO clear match
    # keep their own distinct raw color (computed per row, since "cluster 3"
    # in Before-CL and "cluster 3" in After-CL are unrelated ids).
    before_clear = cluster_majority_labels(before_rows, min_fraction=0.7)
    after_clear = cluster_majority_labels(after_rows, min_fraction=0.7)
    before_ids_sorted = sorted({c for *_junk, c in before_spans if before_clear.get(c) is None})
    after_ids_sorted = sorted({c for *_junk, c in after_spans if after_clear.get(c) is None})
    before_shades = assign_motif_shades(before_clear, before_rows)
    after_shades = assign_motif_shades(after_clear, after_rows)

    for y, row_label, spans, is_cluster_row, _rows in row_defs:
        ax.text(0, y + bar_height + 0.08, row_label, fontsize=11, fontweight="bold",
                va="bottom", ha="left")
        ax.broken_barh([(0, max_bar)], (y, bar_height), facecolors="white",
                        edgecolors="#bbbbbb", hatch="//")
        clear = before_clear if row_label == before_label else after_clear
        shades = before_shades if row_label == before_label else after_shades
        ids_sorted = before_ids_sorted if row_label == before_label else after_ids_sorted
        for bar_start, bar_end, true_label, cluster in spans:
            if is_cluster_row:
                clear_maj = clear.get(cluster)
                color = shades[cluster] if clear_maj is not None \
                    else raw_cluster_color(cluster, ids_sorted)
            else:
                color = UNANNOTATED_COLOR if true_label is None else motif_color(true_label)
            ax.broken_barh([(bar_start, bar_end - bar_start)], (y, bar_height),
                            facecolors=color, edgecolors="white", linewidth=0.3)

    ax.set_xlim(0, max_bar)
    ax.set_ylim(0, 2 * slot_height + bar_height + 0.3)
    ax.set_yticks([])
    ax.set_xlabel("Measure")
    ax.set_xticks(range(0, int(max_bar) + 1))
    ax.set_xticklabels([str(t + 1) for t in range(0, int(max_bar) + 1)], fontsize=8)
    ax.set_title(f"Motif Discovery (reconstructed): {piece_name}", fontsize=15, fontweight="bold")

    n_true_labels = len({t for *_junk, t, _c in gt_true_spans if t is not None})
    legend_handles = [mpatches.Patch(color=motif_color(l), label=f"Motif {l+1}")
                       for l in range(n_true_labels)]
    legend_handles.append(mpatches.Patch(color=UNANNOTATED_COLOR, label="Unannotated"))
    for row_label, shades, clear in ((before_label, before_shades, before_clear),
                                      (after_label, after_shades, after_clear)):
        for c in sorted(shades):
            legend_handles.append(mpatches.Patch(
                color=shades[c], label=f"{row_label}: cluster {c} (~Motif {clear[c]+1})"))
    for c in before_ids_sorted:
        legend_handles.append(mpatches.Patch(color=raw_cluster_color(c, before_ids_sorted),
                                              label=f"{before_label}: cluster {c} (no match)"))
    for c in after_ids_sorted:
        legend_handles.append(mpatches.Patch(color=raw_cluster_color(c, after_ids_sorted),
                                              label=f"{after_label}: cluster {c} (no match)"))
    legend_handles.append(mpatches.Patch(facecolor="white", edgecolor="#bbbbbb", hatch="//",
                                          label="No window here"))
    legend_y = -0.08 - 0.3 / n_rows
    ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, legend_y),
              ncol=4, fontsize=9, frameon=False)

    fig.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"3-row pattern map written -> {out_png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrain-report", required=True)
    ap.add_argument("--pretrain-label", default="pretrain_dpitch")
    ap.add_argument("--cl-report", required=True)
    ap.add_argument("--cl-label", default="v19+attnpool")
    ap.add_argument("--piece", default="Debussy-Syrinx")
    ap.add_argument("--before-row-label", default="Before CL (pretrain)")
    ap.add_argument("--after-row-label", default="After CL (v3)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    measures = load_measures(args.piece)
    before_rows = parse_single_report(args.pretrain_report, args.pretrain_label)
    after_rows = parse_single_report(args.cl_report, args.cl_label)

    # Ground truth spans: use the "After CL" report's windowing/labels as the
    # timeline reference (both reports use the same --beat_len windows, so
    # either would do; After CL's is what the poster figure's GT row used).
    gt_spans = build_spans(after_rows, measures)
    before_spans = build_spans(before_rows, measures)
    after_spans = build_spans(after_rows, measures)

    max_bar = max(len(measures),
                  max(s[1] for s in gt_spans + before_spans + after_spans))

    plot_3row(gt_spans, before_rows, after_rows, before_spans, after_spans, args.piece, max_bar,
              args.before_row_label, args.after_row_label, args.out)


if __name__ == "__main__":
    main()
