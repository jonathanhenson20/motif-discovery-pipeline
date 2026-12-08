#!/usr/bin/env python3
"""
urpattern_boundary_refine.py

Post-processing addition on top of urpattern_eval.py's v9-style pipeline
(non-overlapping 1-beat windows, Otsu threshold on the FULL similarity
matrix -- see conversation: this simple approach was found to substantially
outperform motif_multiscale.py's multiwidth pipeline on both
Bach-CelloSuite1-3Courante and Debussy-Syrinx, for both pretrained and v12
checkpoints -- pattern maps showed near-total coverage matching ground
truth vs. multiwidth's near-zero final occurrences on the same pieces).

Does NOT touch urpattern_eval.py itself, and does NOT reintroduce any of
the multiwidth-specific machinery that caused problems there (independent
multi-width candidate generation, overlap-masking before clustering,
cross-width reconciliation) -- none of that applies here anyway, since
there's exactly one window width and windows never overlap by construction.

Adds exactly one thing: per-occurrence BOUNDARY REFINEMENT. The v9-style
pipeline reports a cluster's occurrence as whichever run of consecutive
same-cluster 1-beat windows it spans -- quantized to the beat grid, which
may not be the real note-level boundary (a motif can start/end mid-beat).
This reuses best_subspan_trim (already validated in motif_multiscale.py,
unmodified) to trim each run down to its best-matching contiguous sub-span
of actual notes, against that cluster's own centroid (mean pooled embedding
of every window already assigned to it by the v9-style pipeline's own
clustering -- that clustering decision itself is untouched).

Usage:
    python urpattern_boundary_refine.py --piece Bach-CelloSuite1-3Courante \
        --ckpt ~/contrastive/runs/40songs_1bar_v12/backbone_finetuned.ckpt \
        --beat_len 1.0 \
        --out-dir ~/analysis_out/pattern_recognition/urpattern_boundary_refine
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import urpattern_eval as U
import motif_multiscale as MM

DEVICE = U.DEVICE


def group_consecutive_runs(cluster_labels):
    """Groups window indices into runs of consecutive (adjacent-index)
    windows sharing the same cluster label. Assumes windows are already in
    ascending time order (true for make_beat_windows' own output). Returns
    [(cluster, [idx, ...]), ...] -- each idx list is contiguous in the
    original window order."""
    runs = []
    cur_cluster, cur_idxs = None, []
    for i, c in enumerate(cluster_labels):
        if cur_idxs and c == cur_cluster:
            cur_idxs.append(i)
        else:
            if cur_idxs:
                runs.append((cur_cluster, cur_idxs))
            cur_cluster, cur_idxs = c, [i]
    if cur_idxs:
        runs.append((cur_cluster, cur_idxs))
    return runs


def build_merged_snippet(piece_dict, start, end):
    """Sounding-note snippet covering [start, end) -- same note-membership
    rule as motif_multiscale.make_multiwidth_windows (a note counts if its
    sounding interval overlaps the span, not just its onset), factored out
    here for a single arbitrary span instead of a grid sweep."""
    all_notes = []
    for m in piece_dict["measures"]:
        m_start = float(m["start"])
        for n in m["notes"]:
            abs_start = m_start + float(n["start"])
            abs_end = abs_start + float(n.get("dur", 0))
            if abs_start < end and abs_end > start:
                all_notes.append({k: v for k, v in n.items()})
    synthetic_measure = {"start": start, "dur": end - start, "num": int(start), "notes": all_notes}
    return {
        "name": piece_dict["name"],
        "metadata": {"beat_len": end - start, "t_start": start},
        "measures": [synthetic_measure],
    }


def refine_runs(model, piece_dict, window_starts, cluster_labels, pooled_embeddings,
                 beat_len, min_run_windows=1, pad_beats=4.0, extend_beats=0.0):
    """For each run of consecutive same-cluster windows, refine its raw
    beat-grid span via best_subspan_trim against that cluster's centroid
    (mean of the v9-style pipeline's own pooled per-window embeddings for
    every window in the cluster -- the clustering decision itself is
    unchanged, only the reported boundary is refined). Returns
    [{cluster, raw_span, span, n_notes_kept, centroid_sim}, ...].

    extend_beats > 0 pulls in notes from up to that many beats on EACH side
    of the raw run before calling best_subspan_trim, widening its candidate
    pool beyond the run's own boundary -- best_subspan_trim itself can only
    ever shrink whatever note set it's given (exhaustive contiguous-sub-span
    search within a fixed pool), it has no way to reach outside a run to
    pull in a neighboring window on its own. This is what actually lets a
    span grow past its raw beat-quantized boundary (e.g. recover a true
    1.5-beat motif that raw clustering only grouped as 1 beat) instead of
    only ever trimming down. extend_beats=0 (default) reproduces the
    original shrink-only behavior exactly."""
    centroids = {}
    for c in set(cluster_labels):
        idxs = [i for i, l in enumerate(cluster_labels) if l == c]
        centroids[c] = pooled_embeddings[idxs].mean(axis=0)

    refined = []
    for cluster, idxs in group_consecutive_runs(cluster_labels):
        if len(idxs) < min_run_windows:
            continue
        start = window_starts[idxs[0]]
        end = window_starts[idxs[-1]] + beat_len
        search_start = max(0.0, start - extend_beats)
        search_end = end + extend_beats
        snippet = build_merged_snippet(piece_dict, search_start, search_end)
        embedded = MM.embed_windows_with_notes(model, piece_dict, [("run", snippet)], pad_beats=pad_beats)
        if not embedded:
            continue
        window = embedded[0]
        kept_items, _, best_sim = MM.best_subspan_trim(window, centroids[cluster])
        if not kept_items:
            continue
        kept_midi_idx = [idx for idx, _ in kept_items]
        trimmed_span = MM.refine_span_from_notes(piece_dict, kept_midi_idx)
        refined.append({
            "cluster": int(cluster),
            "raw_span": (start, end),
            "span": trimmed_span if trimmed_span else (start, end),
            "n_notes_kept": len(kept_midi_idx),
            "centroid_sim": best_sim,
        })
    return refined


def plot_refinement(piece_dict, piece_name, refined, true_runs, out_path):
    """Two-row timeline: raw (beat-grid-quantized) run spans on top,
    refined (best_subspan_trim-boundary) spans below -- so the effect of
    refinement is directly visible against the same true-motif reference
    used by motif_multiscale.py's own plots."""
    if not refined:
        print(f"  no refined occurrences for {piece_name}, skipping plot")
        return

    all_spans = [o["raw_span"] for o in refined] + [o["span"] for o in refined]
    if true_runs:
        all_spans += [(s, e) for s, e, _ in true_runs]
    t_min = min(s for s, e in all_spans)
    t_max = max(e for s, e in all_spans)

    motif_labels_extra = [l for _, _, l in true_runs] if true_runs else None
    combined_motif_labels = []
    combined_cluster_labels = []
    if true_runs:
        for o in refined:
            # match colors using raw_span, not the trimmed span -- raw_span is
            # the more complete, more accurate boundary (measured: 0.57 IoU vs
            # 0.40 for refined), so it's the more reliable one to vote on which
            # true motif a cluster represents. Using the trimmed span here was
            # a real bug: it could color-match a cluster based on its LESS
            # accurate span, then paint that same (possibly wrong) color onto
            # the raw row too, making raw look worse than it actually is.
            best_overlap, best_label = 0.0, -1
            for s, e, l in true_runs:
                ov = max(0.0, min(o["raw_span"][1], e) - max(o["raw_span"][0], s))
                if ov > best_overlap:
                    best_overlap, best_label = ov, l
            combined_motif_labels.append(best_label)
            combined_cluster_labels.append(o["cluster"])
    motif_colors, cluster_colors, cluster_to_matched_motif = U._match_colors(
        combined_motif_labels or [-1], combined_cluster_labels or [0], extra_motif_labels=motif_labels_extra)

    n_rows = 2 + (1 if true_runs else 0)
    row_h = 0.5
    fig_width = min(max(10, (t_max - t_min) * 0.35), 26)
    fig, axes = plt.subplots(n_rows, 1, figsize=(fig_width, 1.0 + row_h * n_rows + 0.8), sharex=True)

    row_i = 0
    if true_runs:
        ax = axes[row_i]
        for s, e, l in true_runs:
            ax.barh(0, e - s, left=s, height=0.85, color=motif_colors.get(l, "#dddddd"),
                    edgecolor="white", linewidth=0.4, align="edge")
        ax.set_ylim(-0.15, 0.85)
        ax.set_yticks([])
        ax.set_ylabel("true motif", fontsize=9, rotation=0, ha="right", va="center")
        row_i += 1

    for key, label in [("raw_span", "raw (beat-quantized)"), ("span", "refined (best_subspan_trim)")]:
        ax = axes[row_i]
        for o in refined:
            s, e = o[key]
            color = cluster_colors.get(o["cluster"], "#999999")
            ax.barh(0, e - s, left=s, height=0.85, color=color, edgecolor="white", linewidth=0.4, align="edge")
        ax.set_ylim(-0.15, 0.85)
        ax.set_yticks([])
        ax.set_ylabel(label, fontsize=9, rotation=0, ha="right", va="center")
        row_i += 1

    measure_starts = [float(m["start"]) for m in piece_dict["measures"] if t_min - 1 <= m["start"] <= t_max + 1]
    measure_nums = {float(m["start"]): m.get("num", "?") for m in piece_dict["measures"]}
    for ax in axes:
        for ms in measure_starts:
            ax.axvline(ms, color="#444444", linewidth=1.0, linestyle="--", alpha=0.9, zorder=3)
    axes[-1].set_xticks(measure_starts)
    axes[-1].set_xticklabels([f"M{measure_nums[ms]}" for ms in measure_starts], rotation=90, fontsize=7)
    axes[-1].set_xlim(t_min, t_max)
    axes[0].set_title(f"{piece_name} -- v9-style clustering, raw vs. boundary-refined", fontweight="bold")

    # true-motif row had colored bars but no legend at all -- a viewer had no
    # way to read off which color is which real motif number except by
    # indirectly cross-referencing the cluster legend's "(= motif X)" text,
    # and only for clusters that happened to match one. Matches the
    # motif_legend + fig.add_artist convention urpattern_eval.py's own
    # plot_pattern_timeline already uses for the same two-legend situation.
    motif_handles = [mpatches.Patch(color=c, label=f"motif {m + 1}" if m >= 0 else "unannotated")
                      for m, c in sorted(motif_colors.items())]
    motif_legend = fig.legend(handles=motif_handles, loc="lower center", bbox_to_anchor=(0.5, -0.05),
                               ncol=min(8, len(motif_handles)), fontsize=7, title="true motif")
    fig.add_artist(motif_legend)

    handles = [
        mpatches.Patch(color=c, label=(f"cluster {cl} (= motif {cluster_to_matched_motif[cl] + 1})"
                                        if cl in cluster_to_matched_motif else f"cluster {cl}"))
        for cl, c in sorted(cluster_colors.items(), key=lambda kv: (kv[0] is None, kv[0]))
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.15),
               ncol=min(6, len(handles)), fontsize=7, title="model cluster")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved refinement plot -> {out_path}")


# moved to urpattern_eval.py so motif_multiscale.py can use it too without
# an import cycle (motif_multiscale is itself a dependency of this module) --
# aliased here so existing `from urpattern_boundary_refine import
# score_against_truth` call sites keep working unchanged.
score_against_truth = U.score_against_truth


def shuffled_baseline_iou(window_starts, cluster_labels, beat_len, true_runs, n_shuffles=20, seed=0):
    """Trivial baseline: same number of clusters, same cluster-size
    distribution, but labels randomly permuted across windows before
    grouping into runs -- isolates "is the embedding-based clustering doing
    real work" from "does any reasonably-sized contiguous grouping overlap
    ground truth somewhat just by construction" (real motifs are also
    multi-beat contiguous spans, so even meaningless groupings of the right
    rough size will show SOME non-zero overlap by chance). Averaged over
    n_shuffles random permutations for a stable number."""
    rng = np.random.RandomState(seed)
    labels = np.array(cluster_labels)
    ious = []
    for _ in range(n_shuffles):
        shuffled = labels.copy()
        rng.shuffle(shuffled)
        raw_spans = []
        for cluster, idxs in group_consecutive_runs(list(shuffled)):
            start = window_starts[idxs[0]]
            end = window_starts[idxs[-1]] + beat_len
            raw_spans.append({"raw_span": (start, end)})
        ious.append(score_against_truth(raw_spans, "raw_span", true_runs))
    return float(np.mean(ious))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--piece", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--beat_len", type=float, default=1.0)
    ap.add_argument("--step", type=float, default=None,
                     help="grid step in beats for the base windows; defaults to --beat_len "
                          "(non-overlapping). A smaller step gives overlapping/sliding windows.")
    ap.add_argument("--threshold", default="auto", help="'auto' (Otsu) or a float")
    ap.add_argument("--pad-beats", type=float, default=4.0)
    ap.add_argument("--min-run-windows", type=int, default=1)
    ap.add_argument("--extend-beats", type=float, default=0.0,
                     help="pull in notes from up to this many beats on EACH side of a raw run "
                          "before trimming, so best_subspan_trim can grow a span past its raw "
                          "boundary (e.g. recover a true 1.5-beat motif from a 1-beat raw run), "
                          "not just shrink it. 0.0 (default) = original shrink-only behavior.")
    ap.add_argument("--out-dir", default=_os.path.join(_P.HOME_ANALYSIS_OUT, "pattern_recognition/urpattern_boundary_refine"))
    ap.add_argument("--ckpt-label", default=None)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_label = args.ckpt_label or os.path.basename(os.path.dirname(os.path.abspath(args.ckpt)))
    model = U.load_model(args.ckpt)

    piece_dict = U.load_piece(args.piece)
    piece_dict = U.drop_pickup_measure(piece_dict)
    note_to_motif = U.load_annotations(args.piece)
    true_runs = U.true_motif_runs(piece_dict, note_to_motif)
    # true_motif_runs tiles the WHOLE piece (including unannotated stretches,
    # tagged label=-1) -- score_against_truth ignores the label field, so an
    # unfiltered true_runs lets any span (including shuffled_baseline_iou's
    # random ones) score IoU against background filler instead of only real
    # ground-truth motifs. Filter -1 out before scoring against it.
    scoring_true_runs = [(s, e, l) for s, e, l in true_runs if l != -1]

    windows = U.make_beat_windows(piece_dict, beat_len=args.beat_len, step=args.step)
    window_starts = [snippet["metadata"]["t_start"] for _, snippet in windows]
    step_desc = f"step={args.step}" if args.step is not None and args.step != args.beat_len else "non-overlapping"
    print(f"  {len(windows)} {args.beat_len}-beat windows ({step_desc})", flush=True)

    pooled = np.array([U.get_embedding(model, snippet) for _, snippet in windows])
    mean = pooled.mean(axis=0)
    centered = pooled - mean
    sim = U.cosine_sim_matrix(centered)
    threshold = U.auto_threshold(sim) if args.threshold == "auto" else float(args.threshold)
    print(f"  threshold={'auto->'+format(threshold, '.4f') if args.threshold=='auto' else threshold}", flush=True)
    cluster_labels = U.cluster_windows(sim, threshold)
    print(f"  {len(set(cluster_labels))} clusters from {len(windows)} windows", flush=True)

    # centroid-to-centroid similarity between clusters, so "how different are
    # cluster X and cluster Y really" has a direct number instead of relying
    # on eyeballing the plot -- these are CENTERED embeddings (same space
    # clustering itself used), so 0 is the "no more similar than average"
    # baseline, not literal orthogonality.
    uniq_clusters = sorted(set(cluster_labels))
    centroids = {c: centered[[i for i, l in enumerate(cluster_labels) if l == c]].mean(axis=0)
                 for c in uniq_clusters}
    print("  cluster centroid similarity (centered):", flush=True)
    for a in uniq_clusters:
        row = "    " + " ".join(f"c{a}-c{b}={U.cosine_sim_matrix(np.array([centroids[a], centroids[b]]))[0, 1]:.3f}"
                                  for b in uniq_clusters if b > a)
        if row.strip():
            print(row, flush=True)

    refined = refine_runs(model, piece_dict, window_starts, cluster_labels, pooled,
                           args.beat_len, min_run_windows=args.min_run_windows, pad_beats=args.pad_beats,
                           extend_beats=args.extend_beats)
    print(f"  {len(refined)} refined occurrences (runs of >= {args.min_run_windows} window(s))", flush=True)

    raw_iou = score_against_truth(refined, "raw_span", scoring_true_runs)
    refined_iou = score_against_truth(refined, "span", scoring_true_runs)
    baseline_iou = shuffled_baseline_iou(window_starts, cluster_labels, args.beat_len, scoring_true_runs)
    print(f"  mean best-match IoU vs ground truth: raw={raw_iou:.4f}  refined={refined_iou:.4f}  "
          f"shuffled_baseline={baseline_iou:.4f}", flush=True)

    step_label = f"_step{args.step}" if args.step is not None and args.step != args.beat_len else ""
    out_json = os.path.join(args.out_dir, f"boundary_refine_{args.piece}_{ckpt_label}_{args.beat_len}beat{step_label}.json")
    with open(out_json, "w") as f:
        json.dump({"occurrences": refined, "raw_iou": raw_iou, "refined_iou": refined_iou,
                    "shuffled_baseline_iou": baseline_iou}, f, indent=2)
    print(f"  Saved spans -> {out_json}")

    out_png = os.path.join(args.out_dir, f"boundary_refine_{args.piece}_{ckpt_label}_{args.beat_len}beat{step_label}.png")
    plot_refinement(piece_dict, args.piece, refined, true_runs, out_png)


if __name__ == "__main__":
    main()
