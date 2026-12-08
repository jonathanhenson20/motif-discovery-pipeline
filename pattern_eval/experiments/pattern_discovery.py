"""
pattern_discovery.py

Finds recurring patterns within a single song by computing pairwise mean-centered
cosine similarities across all its "ref" window embeddings, then grouping windows
that mutually exceed a similarity threshold.

Rewritten to use the current analysis_out/<checkpoint>/<dataset>/{N}bar_* structure
(previously read from the stale pitch_transformations/results/ metadata.json format)
and to center by the song's own mean before computing similarity -- raw cosine
similarity was ~0.85-0.99 for nearly all pairs regardless of whether they were
actually related (see centering_gap_analysis.py), which made the old 0.95 threshold
meaningless. Centered similarity spreads out (-1 to ~1, most random pairs near 0),
so recurring-pattern candidates should be an actual outlier cluster instead of
"everything above an arbitrary line."

Usage:
    python pattern_discovery.py \
        --analysis_dir ~/transformations/analysis_out/pretraining \
        --dataset nottingham --bars 4 \
        --threshold 0.6
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()

import os
import sys
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# (repo code folders are on sys.path via paths.add_code_paths())
import analyze_transforms as AT

JSONL_DIR = _os.path.join(_P.DATA_ROOT, "processed_jsonl_files")
NO_SUFFIX_DATASETS = {"cocopops", "essen", "nottingham"}


def resolve_jsonl(dataset):
    fname = f"{dataset}.jsonl" if dataset in NO_SUFFIX_DATASETS else f"{dataset}_processed.jsonl"
    return os.path.join(JSONL_DIR, fname)


def build_window_to_measure_map(dataset, chunk_bars, stride_bars, min_density=0.5):
    """window index -> (first_measure_num, last_measure_num), matching how
    analyze_transforms.py picked its song and sliced windows for this dataset."""
    jsonl = resolve_jsonl(dataset)
    song_idx, _ = AT.pick_best_song(jsonl, chunk_bars=chunk_bars, min_density=min_density)
    with open(jsonl) as f:
        songs = [line for line in f if line.strip()]
    song = json.loads(songs[song_idx])
    measures = song.get("measures", [])
    start_m = AT._first_full_measure(measures)

    mapping = {}
    w_idx = 0
    for s in range(start_m, len(measures) - chunk_bars + 1, stride_bars):
        chunk = measures[s: s + chunk_bars]
        first_num = chunk[0].get("num", s)
        last_num = chunk[-1].get("num", s + chunk_bars - 1)
        mapping[w_idx] = (first_num, last_num)
        w_idx += 1
    return mapping
from itertools import combinations


def cosine_sim_matrix(vecs):
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    normed = vecs / (norms + 1e-10)
    return normed @ normed.T


def cluster_pairs(pairs, n):
    """Union-find grouping of windows that are mutually above threshold."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        parent[find(a)] = find(b)

    for i, j in pairs:
        union(i, j)

    groups = {}
    for i in range(n):
        root = find(i)
        groups.setdefault(root, []).append(i)
    return [g for g in groups.values() if len(g) > 1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis_dir", required=True,
                        help="e.g. ~/transformations/analysis_out/pretraining")
    parser.add_argument("--dataset", required=True, help="e.g. nottingham")
    parser.add_argument("--bars", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.6,
                        help="mean-centered cosine similarity threshold (NOT the same "
                             "scale as the old raw-similarity 0.95 default)")
    parser.add_argument("--min_distance", type=int, default=4,
                        help="minimum window-index distance to count as a recurring pattern "
                             "(avoids trivially flagging adjacent/overlapping windows)")
    parser.add_argument("--output_dir", default=None)
    args = parser.parse_args()

    analysis_dir = os.path.expanduser(args.analysis_dir)
    base = os.path.join(analysis_dir, args.dataset)
    output_dir = os.path.expanduser(args.output_dir) if args.output_dir else os.path.join(
        analysis_dir, "pattern_discovery"
    )
    os.makedirs(output_dir, exist_ok=True)

    emb = np.load(os.path.join(base, f"{args.bars}bar_embeddings.npy"))
    lt = np.load(os.path.join(base, f"{args.bars}bar_labels_transform.npy"), allow_pickle=True)
    lw = np.load(os.path.join(base, f"{args.bars}bar_labels_window.npy"), allow_pickle=True)

    ref_mask = lt == "ref"
    ref_win = lw[ref_mask]
    order = np.argsort(ref_win)
    vecs = emb[ref_mask][order]
    win_idx = ref_win[order]
    n = len(vecs)

    mean = vecs.mean(axis=0)
    centered = vecs - mean

    labels = [f"w{w:03d}" for w in win_idx]

    print(f"Dataset: {args.dataset}  ({n} windows, {args.bars}-bar)")
    print(f"Threshold: {args.threshold} (mean-centered cosine similarity)\n")

    sim = cosine_sim_matrix(centered)

    pairs = [
        (i, j) for i, j in combinations(range(n), 2)
        if sim[i, j] >= args.threshold
        and abs(int(win_idx[i]) - int(win_idx[j])) >= args.min_distance
    ]

    print(f"Similar pairs (centered sim >= {args.threshold}, min_distance >= {args.min_distance} windows):")
    if pairs:
        for i, j in pairs:
            print(f"  {labels[i]} <-> {labels[j]}  sim={sim[i,j]:.4f}")
    else:
        print("  (none above threshold)")

    try:
        measure_map = build_window_to_measure_map(args.dataset, args.bars, args.bars)
    except Exception as e:
        print(f"[warn] could not build window->measure map: {e}")
        measure_map = {}

    def with_measures(i):
        w = int(win_idx[i])
        if w in measure_map:
            first, last = measure_map[w]
            return f"{labels[i]}(m{first}-{last})"
        return labels[i]

    groups = cluster_pairs(pairs, n)
    print(f"\nPattern groups ({len(groups)} found):")
    for g_idx, group in enumerate(groups):
        group_labels = [with_measures(i) for i in sorted(group)]
        print(f"  Pattern {g_idx+1}: {', '.join(group_labels)}")

    # Reorder so group members sit together as visual blocks, instead of scattered
    # across the raw time-order matrix -- essential once n gets large (e.g. 1-bar,
    # hundreds of windows), where a time-ordered heatmap is unreadable regardless
    # of figure size, but a grouped one still shows clear block structure.
    grouped_idx = [i for g in groups for i in sorted(g)]
    singleton_idx = [i for i in range(n) if i not in set(grouped_idx)]
    order = grouped_idx + singleton_idx
    sim_sorted = sim[np.ix_(order, order)]
    sorted_labels = [labels[i] for i in order]

    # group boundaries in the reordered matrix, for separator lines/annotations
    boundaries = []
    pos = 0
    for g in groups:
        boundaries.append((pos, pos + len(g)))
        pos += len(g)

    dense = n > 60  # skip per-cell tick labels/boxes above this size, too crowded to read
    fig_size = min(20, max(6, n * 0.35)) if not dense else 14
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.9))
    im = ax.imshow(sim_sorted, vmin=-1.0, vmax=1.0, cmap="RdYlGn", aspect="auto")
    plt.colorbar(im, ax=ax, label="mean-centered cosine similarity")

    if not dense:
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(sorted_labels, rotation=90, fontsize=6)
        ax.set_yticklabels(sorted_labels, fontsize=6)
        # redraw pair boxes in the new (sorted) coordinate frame
        pos_of = {orig_i: new_i for new_i, orig_i in enumerate(order)}
        for i, j in pairs:
            ni, nj = pos_of[i], pos_of[j]
            for (r, c) in [(ni, nj), (nj, ni)]:
                ax.add_patch(mpatches.Rectangle(
                    (c - 0.5, r - 0.5), 1, 1,
                    fill=False, edgecolor="black", linewidth=1.2
                ))
    else:
        ax.set_xticks([])
        ax.set_yticks([])
        for start, end in boundaries:
            ax.axhline(start - 0.5, color="black", linewidth=0.6)
            ax.axvline(start - 0.5, color="black", linewidth=0.6)
        if boundaries:
            ax.axhline(boundaries[-1][1] - 0.5, color="black", linewidth=0.6)
            ax.axvline(boundaries[-1][1] - 0.5, color="black", linewidth=0.6)
        for g_idx, (start, end) in enumerate(boundaries):
            mid = (start + end) / 2
            ax.annotate(f"P{g_idx+1}\n({end-start})", xy=(mid, start), xytext=(mid, -n * 0.02),
                        ha="center", va="top", fontsize=7, annotation_clip=False)

    ax.set_title(f"{args.dataset} — {args.bars}-bar window similarity (mean-centered)\n"
                 f"threshold={args.threshold}, sorted by pattern group ({len(groups)} groups, "
                 f"{n - len(grouped_idx)} ungrouped)", fontweight="bold")

    plt.tight_layout()
    out_path = os.path.join(output_dir, f"pattern_discovery_{args.dataset}_{args.bars}bar.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nHeatmap saved -> {out_path}")

    # --- structure map: one strip, windows in temporal order, colored by pattern group ---
    # This answers "where in the song does each pattern occur" directly -- the NxN
    # heatmap answers "which windows are similar" but doesn't show layout over time.
    group_of = {}
    for g_idx, group in enumerate(groups):
        for i in group:
            group_of[i] = g_idx
    colors = plt.cm.tab20.colors
    # figure width should track the actual measure span (the x-axis is measure
    # number, roughly constant for a given song regardless of bar size), NOT the
    # window count -- 1-bar has ~4x the windows of 4-bar over the SAME timeline,
    # scaling width by n made 1-bar's plot balloon for no real reason.
    x_max = max((b for fl in measure_map.values() for b in fl), default=n) if measure_map else n

    # The bar strip itself should render at the same physical (inch/pixel) height
    # regardless of pattern count, but the legend below it grows with more patterns
    # (31 patterns needs ~6 legend rows vs. 4-bar's ~2) -- with a single fixed-height
    # figure + bbox_inches="tight", more legend rows just shrink the bar strip's
    # SHARE of the saved image instead of growing the canvas, which is why 1-bar's
    # strip looked much thinner than 2-bar/4-bar's even at the same data height=0.8.
    # A 2-row gridspec with an explicit inch-based height ratio keeps the top
    # (bar strip) row's absolute height constant; only the bottom (legend) row grows.
    legend_ncol = min(6, len(groups)) if groups else 1
    legend_rows = -(-len(groups) // legend_ncol) if groups else 0  # ceil div
    top_in = 1.6
    legend_in = 0.28 * legend_rows + 0.4
    fig2 = plt.figure(figsize=(max(10, x_max * 0.05), top_in + legend_in))
    gs = fig2.add_gridspec(nrows=2, height_ratios=[top_in, legend_in])
    ax2 = fig2.add_subplot(gs[0])
    legend_ax = fig2.add_subplot(gs[1])
    legend_ax.axis("off")
    for i in range(n):
        w = int(win_idx[i])
        first_last = measure_map.get(w)
        x0 = first_last[0] if first_last else w
        width = (first_last[1] - first_last[0] + 1) if first_last else 1
        if i in group_of:
            color = colors[group_of[i] % 20]
        else:
            color = "#dddddd"
        ax2.barh(0, width, left=x0, height=0.8, color=color, edgecolor="white", linewidth=0.5)
    x_label = "measure number" if measure_map else "window index"
    ax2.set_xlabel(x_label)
    ax2.set_yticks([])

    # explicit, dense measure-number ticks/gridlines instead of matplotlib's default
    # sparse auto-ticks (e.g. only 100/200/300) -- makes it possible to actually read
    # off where a pattern starts/ends without guessing between tick marks.
    tick_step = 10 if x_max <= 200 else (20 if x_max <= 600 else 50)
    ticks = list(range(0, int(x_max) + tick_step, tick_step))
    ax2.set_xticks(ticks)
    ax2.set_xticklabels(ticks, fontsize=7, rotation=90)
    ax2.set_xlim(0, x_max + 1)
    ax2.grid(True, axis="x", which="major", color="black", alpha=0.2, linewidth=0.6)
    ax2.set_title(f"{args.dataset} — {args.bars}-bar pattern map over time "
                  f"({len(groups)} patterns, grey = ungrouped)", fontweight="bold")
    if groups:
        handles = [mpatches.Patch(color=colors[g % 20], label=f"Pattern {g+1} (n={len(groups[g])})")
                   for g in range(len(groups))]
        legend_ax.legend(handles=handles, loc="upper center", ncol=legend_ncol, fontsize=7,
                          mode="expand", borderaxespad=0)
    fig2.tight_layout()
    map_path = os.path.join(output_dir, f"pattern_map_{args.dataset}_{args.bars}bar.png")
    fig2.savefig(map_path, dpi=150)
    print(f"Pattern map saved -> {map_path}")


if __name__ == "__main__":
    main()
