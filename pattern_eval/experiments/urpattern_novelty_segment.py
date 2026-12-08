#!/usr/bin/env python3
"""
urpattern_novelty_segment.py

Unsupervised motif-boundary detection via self-similarity + novelty curve
(Foote, "Automatic Audio Segmentation Using a Measure of Audio Novelty",
ICME 2000) -- a genuinely different approach from motif_multiscale.py's
fixed-grid-then-trim pipeline (see conversation: that approach's boundaries
were always quantized to a fixed window grid, and best_subspan_trim's
post-hoc trimming measurably made things WORSE against ground truth, not
better -- raw=0.57 mean IoU vs refined=0.40-0.46, on the same real piece
that also has a 0.49 shuffled-label baseline).

Instead of fixed windows, this derives segment boundaries NATIVELY from
where a self-similarity matrix's own local structure changes: build an SSM
over a sequence of per-beat embeddings, convolve a small checkerboard
kernel along its diagonal (+1 on same-side quadrants -- "before-vs-before",
"after-vs-after" -- -1 on cross quadrants -- "before-vs-after"), and treat
peaks in the resulting 1D novelty curve as boundaries: a peak means
"what's just before this point and what's just after are each internally
consistent, but different from each other," which is exactly what a real
motif boundary looks like. Segments between consecutive boundaries are the
candidate motif-occurrence spans -- variable length, data-driven, not
quantized to any fixed grid -- which then get embedded and clustered (same
Otsu-threshold clustering urpattern_eval.py already uses) to find which
segments actually recur. No trimming step at all: the segment IS the
boundary, by construction.

Usage:
    python urpattern_novelty_segment.py --piece Bach-CelloSuite1-3Courante \
        --ckpt ~/contrastive/runs/40songs_1bar_v12/backbone_finetuned.ckpt \
        --beat_len 1.0 --kernel-half-width 2 \
        --out-dir ~/analysis_out/pattern_recognition/urpattern_novelty_segment
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import os
import sys
import json
import argparse
import collections
import numpy as np
from scipy.signal import find_peaks
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import urpattern_eval as U
import motif_multiscale as MM
from urpattern_boundary_refine import build_merged_snippet, score_against_truth

DEVICE = U.DEVICE


def checkerboard_kernel(half_width):
    """[2L, 2L] checkerboard: +1 where row/col offsets from the kernel
    center have the SAME sign (same-side quadrants), -1 where they differ
    (cross quadrants). L = half_width. Offsets are centered on half-integers
    (..., -1.5, -0.5, 0.5, 1.5, ...) so no offset is ever exactly 0 (which
    would have an undefined sign)."""
    L = half_width
    offsets = (np.arange(2 * L) - L) + 0.5
    sign = np.sign(offsets)
    return np.outer(sign, sign)


def novelty_curve(sim, half_width):
    """1D novelty curve via checkerboard-kernel convolution along the
    diagonal of a similarity matrix -- see module docstring. Positions
    within half_width of either edge are 0 (kernel doesn't fully fit).
    Min-max normalized to [0, 1] so a single --min-prominence threshold is
    interpretable/comparable across different pieces and checkpoints."""
    n = sim.shape[0]
    kernel = checkerboard_kernel(half_width)
    L = half_width
    curve = np.zeros(n)
    for t in range(L, n - L):
        patch = sim[t - L:t + L, t - L:t + L]
        curve[t] = float(np.sum(patch * kernel))
    if curve.max() > curve.min():
        curve = (curve - curve.min()) / (curve.max() - curve.min())
    return curve


def segments_from_novelty(window_starts, beat_len, curve, min_prominence=0.15, min_distance_beats=1.0):
    """Peaks in the novelty curve -> boundary TIMES -> consecutive
    boundary-to-boundary spans (variable length, data-driven). Always
    includes the piece's own start/end as boundaries even where no peak
    lands. min_distance_beats keeps two peaks from landing closer together
    than a genuinely-shorter motif could be, so this doesn't degenerate
    back into beat-by-beat framing."""
    n = len(curve)
    min_distance = max(1, int(round(min_distance_beats / beat_len)))
    peaks, _ = find_peaks(curve, prominence=min_prominence, distance=min_distance)

    boundary_times = [window_starts[0]]
    for i in sorted(peaks):
        boundary_times.append(window_starts[i])
    boundary_times.append(window_starts[-1] + beat_len)
    boundary_times = sorted(set(boundary_times))

    return [(boundary_times[i], boundary_times[i + 1]) for i in range(len(boundary_times) - 1)]


def segments_from_slope_change(window_starts, beat_len, curve, min_prominence=0.15, min_distance_beats=1.0):
    """Alternative to segments_from_novelty: picks boundaries from CURVATURE
    (how much the curve's own slope is changing, i.e. |second derivative|)
    instead of the curve's absolute height. find_peaks on the raw curve only
    catches clean, isolated bumps -- a real transition that shows up as a
    ramp starting, or a plateau ending (the curve's TREND changing) rather
    than a symmetric spike can sit right at a real boundary without ever
    being the tallest point in its neighborhood, so a height-based peak
    detector can miss it even while the curve is visibly doing something
    different right at that point. Curvature catches "the trend just
    changed here" directly, regardless of the curve's absolute level at
    that point.

    Same boundary-time/span construction as segments_from_novelty, just a
    different signal to search for peaks in."""
    min_distance = max(1, int(round(min_distance_beats / beat_len)))
    slope = np.diff(curve, prepend=curve[0])
    curvature = np.abs(np.diff(slope, prepend=slope[0]))
    if curvature.max() > 0:
        curvature = curvature / curvature.max()
    peaks, _ = find_peaks(curvature, prominence=min_prominence, distance=min_distance)

    boundary_times = [window_starts[0]]
    for i in sorted(peaks):
        boundary_times.append(window_starts[i])
    boundary_times.append(window_starts[-1] + beat_len)
    boundary_times = sorted(set(boundary_times))

    return [(boundary_times[i], boundary_times[i + 1]) for i in range(len(boundary_times) - 1)]


def embed_segments(model, piece_dict, spans, pad_beats=4.0):
    """Pooled (mean) embedding for each variable-length segment -- no
    trimming, the span IS the boundary by construction. Returns list of
    dicts {span, mean_emb} for segments that had at least one note."""
    out = []
    for start, end in spans:
        snippet = build_merged_snippet(piece_dict, start, end)
        embedded = MM.embed_windows_with_notes(model, piece_dict, [("seg", snippet)], pad_beats=pad_beats)
        if not embedded:
            continue
        out.append({"span": (start, end), "mean_emb": embedded[0]["mean_emb"]})
    return out


def cluster_segments(embedded, threshold_method="otsu_separated", threshold_percentile=95.0,
                      fixed_threshold=0.1, min_recurrence=2):
    """Cluster segment embeddings (center -> cosine sim -> Otsu threshold ->
    cluster_windows), same methodology as urpattern_eval.py's own pipeline.
    No NMS needed (segments from one novelty curve pass don't overlap by
    construction -- they're consecutive, non-overlapping spans already).
    Filters to clusters with >= min_recurrence distinct segments. Returns
    list of {span, cluster, cluster_size}."""
    if len(embedded) < 2:
        return []
    emb_matrix = np.array([w["mean_emb"] for w in embedded])
    centered = emb_matrix - emb_matrix.mean(axis=0)
    sim = U.cosine_sim_matrix(centered)
    if threshold_method == "fixed":
        threshold = fixed_threshold
    elif threshold_method == "otsu_separated" or threshold_method == "otsu_all":
        threshold = U.auto_threshold(sim)
    else:
        threshold = float(np.percentile(sim[np.triu_indices(len(sim), k=1)], threshold_percentile))
    labels = U.cluster_windows(sim, threshold)

    counts = collections.Counter(labels)
    out = []
    for w, c in zip(embedded, labels):
        if counts[c] < min_recurrence:
            continue
        out.append({"span": w["span"], "cluster": int(c), "cluster_size": int(counts[c])})
    return out


def plot_segmentation(piece_dict, piece_name, occurrences, true_runs, novelty, window_starts, out_path):
    """Three rows: true motif, novelty curve (so boundary placement is
    directly visible/debuggable), and the resulting clustered segments."""
    if not occurrences:
        print(f"  no recurring segments for {piece_name}, skipping plot")
        return
    all_spans = [o["span"] for o in occurrences]
    if true_runs:
        all_spans += [(s, e) for s, e, _ in true_runs]
    t_min = min(s for s, e in all_spans)
    t_max = max(e for s, e in all_spans)

    motif_labels_extra = [l for _, _, l in true_runs] if true_runs else None
    combined_motif_labels, combined_cluster_labels = [], []
    if true_runs:
        for o in occurrences:
            best_overlap, best_label = 0.0, -1
            for s, e, l in true_runs:
                ov = max(0.0, min(o["span"][1], e) - max(o["span"][0], s))
                if ov > best_overlap:
                    best_overlap, best_label = ov, l
            combined_motif_labels.append(best_label)
            combined_cluster_labels.append(o["cluster"])
    motif_colors, cluster_colors, cluster_to_matched_motif = U._match_colors(
        combined_motif_labels or [-1], combined_cluster_labels or [0], extra_motif_labels=motif_labels_extra)

    fig, axes = plt.subplots(3, 1, figsize=(min(max(10, (t_max - t_min) * 0.35), 26), 3.3),
                              sharex=True, gridspec_kw={"height_ratios": [1, 1.2, 1]})

    ax = axes[0]
    if true_runs:
        for s, e, l in true_runs:
            ax.barh(0, e - s, left=s, height=0.85, color=motif_colors.get(l, "#dddddd"),
                    edgecolor="white", linewidth=0.4, align="edge")
    ax.set_ylim(-0.15, 0.85)
    ax.set_yticks([])
    ax.set_ylabel("true motif", fontsize=9, rotation=0, ha="right", va="center")

    ax = axes[1]
    ax.plot(window_starts, novelty, color="#333333", linewidth=1.0)
    ax.set_ylabel("novelty", fontsize=9, rotation=0, ha="right", va="center")
    ax.set_ylim(0, 1.05)

    ax = axes[2]
    for o in occurrences:
        s, e = o["span"]
        color = cluster_colors.get(o["cluster"], "#999999")
        ax.barh(0, e - s, left=s, height=0.85, color=color, edgecolor="white", linewidth=0.4, align="edge")
    ax.set_ylim(-0.15, 0.85)
    ax.set_yticks([])
    ax.set_ylabel("segmented\n(novelty)", fontsize=9, rotation=0, ha="right", va="center")

    measure_starts = [float(m["start"]) for m in piece_dict["measures"] if t_min - 1 <= m["start"] <= t_max + 1]
    measure_nums = {float(m["start"]): m.get("num", "?") for m in piece_dict["measures"]}
    for ax in axes:
        for ms in measure_starts:
            ax.axvline(ms, color="#444444", linewidth=0.8, linestyle="--", alpha=0.7, zorder=3)
    axes[-1].set_xticks(measure_starts)
    axes[-1].set_xticklabels([f"M{measure_nums[ms]}" for ms in measure_starts], rotation=90, fontsize=7)
    axes[-1].set_xlim(t_min, t_max)
    axes[0].set_title(f"{piece_name} -- novelty-curve segmentation", fontweight="bold")

    handles = [
        mpatches.Patch(color=c, label=(f"cluster {cl} (= motif {cluster_to_matched_motif[cl] + 1})"
                                        if cl in cluster_to_matched_motif else f"cluster {cl}"))
        for cl, c in sorted(cluster_colors.items(), key=lambda kv: (kv[0] is None, kv[0]))
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.12),
               ncol=min(6, len(handles)), fontsize=7, title="model cluster")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved segmentation plot -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--piece", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--beat_len", type=float, default=1.0)
    ap.add_argument("--step", type=float, default=None,
                     help="grid step in beats for the base windows; defaults to --beat_len "
                          "(non-overlapping). A smaller step gives overlapping/sliding windows.")
    ap.add_argument("--kernel-half-width", type=int, default=2,
                     help="checkerboard kernel half-width in beat-window units (2 = 4-beat-wide kernel)")
    ap.add_argument("--boundary-method", default="peaks", choices=["peaks", "slope"],
                     help="'peaks' (default): find_peaks on the novelty curve's own height. "
                          "'slope': find_peaks on the curve's curvature (|second derivative|) instead -- "
                          "catches trend changes (a ramp starting/plateau ending) that don't form a "
                          "clean isolated bump in the raw curve.")
    ap.add_argument("--min-prominence", type=float, default=0.15,
                     help="min peak prominence (on the 0-1 normalized novelty curve) to count as a boundary")
    ap.add_argument("--min-distance-beats", type=float, default=1.0,
                     help="min spacing between two boundaries, in beats")
    ap.add_argument("--min-recurrence", type=int, default=2)
    ap.add_argument("--threshold-method", default="otsu_separated", choices=["otsu_separated", "otsu_all", "fixed"])
    ap.add_argument("--fixed-threshold", type=float, default=0.1)
    ap.add_argument("--pad-beats", type=float, default=4.0)
    ap.add_argument("--out-dir", default=_os.path.join(_P.HOME_ANALYSIS_OUT, "pattern_recognition/urpattern_novelty_segment"))
    ap.add_argument("--ckpt-label", default=None)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_label = args.ckpt_label or os.path.basename(os.path.dirname(os.path.abspath(args.ckpt)))
    model = U.load_model(args.ckpt)

    piece_dict = U.load_piece(args.piece)
    piece_dict = U.drop_pickup_measure(piece_dict)
    note_to_motif = U.load_annotations(args.piece)
    true_runs = U.true_motif_runs(piece_dict, note_to_motif)
    # true_motif_runs tiles the WHOLE piece including unannotated stretches
    # (label=-1); score_against_truth ignores the label, so scoring against
    # unfiltered true_runs lets IoU count matches against background filler.
    scoring_true_runs = [(s, e, l) for s, e, l in true_runs if l != -1]

    windows = U.make_beat_windows(piece_dict, beat_len=args.beat_len, step=args.step)
    window_starts = [snippet["metadata"]["t_start"] for _, snippet in windows]
    step_desc = f"step={args.step}" if args.step is not None and args.step != args.beat_len else "non-overlapping"
    print(f"  {len(windows)} {args.beat_len}-beat windows ({step_desc})", flush=True)

    pooled = np.array([U.get_embedding(model, snippet) for _, snippet in windows])
    mean = pooled.mean(axis=0)
    sim = U.cosine_sim_matrix(pooled - mean)

    curve = novelty_curve(sim, args.kernel_half_width)
    segment_fn = segments_from_slope_change if args.boundary_method == "slope" else segments_from_novelty
    spans = segment_fn(window_starts, args.beat_len, curve,
                        min_prominence=args.min_prominence,
                        min_distance_beats=args.min_distance_beats)
    print(f"  {len(spans)} novelty-derived segments (boundary_method={args.boundary_method}, "
          f"kernel_half_width={args.kernel_half_width}, min_prominence={args.min_prominence})", flush=True)

    embedded = embed_segments(model, piece_dict, spans, pad_beats=args.pad_beats)
    occurrences = cluster_segments(embedded, threshold_method=args.threshold_method,
                                    threshold_percentile=95.0, fixed_threshold=args.fixed_threshold,
                                    min_recurrence=args.min_recurrence)
    print(f"  {len(occurrences)} recurring segments across "
          f"{len(set(o['cluster'] for o in occurrences))} clusters", flush=True)

    iou = score_against_truth(occurrences, "span", scoring_true_runs)
    print(f"  mean best-match IoU vs ground truth: {iou:.4f}", flush=True)

    step_label = f"_step{args.step}" if args.step is not None and args.step != args.beat_len else ""
    # min_prominence/kernel_half_width/min_distance_beats in the filename --
    # without this, two runs that only differ by sensitivity tuning (e.g.
    # min_prominence 0.05 vs 0.02) silently overwrite each other's plot.
    # Confirmed: this exact collision just happened, losing the 0.05 plot.
    tune_label = f"_prom{args.min_prominence}_kw{args.kernel_half_width}_dist{args.min_distance_beats}"
    out_json = os.path.join(args.out_dir, f"novelty_segment_{args.piece}_{ckpt_label}_{args.beat_len}beat{step_label}{tune_label}.json")
    with open(out_json, "w") as f:
        json.dump({"occurrences": occurrences, "iou": iou, "n_segments_total": len(spans)}, f, indent=2)
    print(f"  Saved spans -> {out_json}")

    out_png = os.path.join(args.out_dir, f"novelty_segment_{args.piece}_{ckpt_label}_{args.beat_len}beat{step_label}{tune_label}.png")
    plot_segmentation(piece_dict, args.piece, occurrences, true_runs, curve, window_starts, out_png)


if __name__ == "__main__":
    main()
