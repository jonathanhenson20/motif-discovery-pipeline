"""
smith_waterman_clustering.py

Classical-baseline companion to urpattern_eval.py: instead of clustering
PatternGraph embeddings by cosine similarity, this clusters windows by
Smith-Waterman LOCAL ALIGNMENT of their pitch-INTERVAL sequences (consecutive
MIDI pitch differences, not absolute pitch -- this gives the classical
method transposition-invariance for free, matching what the learned
embeddings get from contrastive training, so a worse score here reflects
genuinely weaker pattern-matching rather than just missing an invariance the
learned model has and this one doesn't).

No model/checkpoint/GPU involved at all -- ground truth (piece loading,
windowing, annotation labels) is reused directly from urpattern_eval.py;
only the similarity matrix is replaced with a Smith-Waterman one, feeding
into the SAME clustering (cluster_windows/affinity_propagation_cluster) and
SAME metrics (ARI, pairwise_classification_metrics,
macro_cluster_classification_metrics, retrieval_metrics) so results are
directly comparable to any urpattern_eval.py report for the same
piece/window config.
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score

from urpattern_eval import (
    load_piece, drop_pickup_measure, load_annotations,
    make_beat_windows, make_windows, make_note_count_windows,
    dominant_motif, dominant_motifs_per_part,
    cluster_windows, affinity_propagation_cluster, auto_threshold,
    pairwise_classification_metrics, macro_cluster_classification_metrics,
    retrieval_metrics, _parse_beat_len_arg,
    plot_pattern_timeline, window_span, true_motif_runs,
)


def plot_sw_heatmap(sim_matrix, window_bars, motif_labels, title, output_path):
    """Same visual as urpattern_eval.py's plot_heatmap, but scaled to [0, 1]
    instead of [-1, 1] -- that convention is for CENTERED COSINE similarity,
    which genuinely ranges negative (anti-correlated embeddings). Smith-
    Waterman similarity here is SW(i,j)/sqrt(SW(i,i)*SW(j,j)); since SW's own
    recurrence floors every cell at 0, it can never be negative. Plotting it
    on a [-1,1] scale compresses all real data into the top half and makes
    red (which means "negative") structurally unreachable regardless of how
    dissimilar two windows actually are -- not a property of the music, a
    mismatched color scale."""
    n = len(window_bars)
    fig, ax = plt.subplots(figsize=(max(6, n * 0.3), max(5, n * 0.3)))
    im = ax.imshow(sim_matrix, vmin=0.0, vmax=1.0, cmap="RdYlGn", aspect="auto")
    plt.colorbar(im, ax=ax)
    tick_labels = [f"bar{bar}(m{ml})" if ml >= 0 else f"bar{bar}"
                   for bar, ml in zip(window_bars, motif_labels)]
    ax.set_xticks(range(n)); ax.set_xticklabels(tick_labels, rotation=90, fontsize=7)
    ax.set_yticks(range(n)); ax.set_yticklabels(tick_labels, fontsize=7)
    ax.set_title(title, fontsize=10)
    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close()


def window_pitch_intervals(window_snippet):
    """Consecutive MIDI pitch differences for one window, sorted by note
    start time (ties broken arbitrarily -- stable sort keeps input order).
    Length is (n_notes - 1); windows have >=2 notes by construction (see
    make_beat_windows/make_windows), so this is never empty."""
    notes = sorted(window_snippet["measures"][0]["notes"], key=lambda n: n["start"])
    pitches = [int(n["pitch"]) for n in notes]
    return [b - a for a, b in zip(pitches, pitches[1:])]


def smith_waterman(seq1, seq2, match=2, mismatch=-1, gap=-1):
    """Standard Smith-Waterman local alignment score (Gotoh-free, linear gap
    penalty -- these interval sequences are short enough, ~5-20 elements,
    that affine gap scoring isn't worth the added complexity). Returns the
    best local alignment score (>=0); does not reconstruct the alignment
    itself since only the score is needed here."""
    n, m = len(seq1), len(seq2)
    if n == 0 or m == 0:
        return 0
    H = np.zeros((n + 1, m + 1), dtype=np.int32)
    best = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            s = match if seq1[i - 1] == seq2[j - 1] else mismatch
            H[i, j] = max(0, H[i - 1, j - 1] + s, H[i - 1, j] + gap, H[i, j - 1] + gap)
            if H[i, j] > best:
                best = H[i, j]
    return int(best)


def sw_similarity_matrix(interval_seqs, match=2, mismatch=-1, gap=-1):
    """Pairwise SW scores, normalized like a cosine similarity via
    sim(i,j) = SW(i,j) / sqrt(SW(i,i) * SW(j,j)) -- the standard
    self-alignment normalization for alignment scores (bounds values to
    roughly [0,1], comparable in range to the cosine similarity matrix
    cluster_windows()/affinity_propagation_cluster() expect)."""
    n = len(interval_seqs)
    self_scores = np.array([smith_waterman(s, s, match, mismatch, gap) for s in interval_seqs])
    self_scores = np.maximum(self_scores, 1e-9)  # guard div-by-zero for degenerate (empty/constant) sequences
    raw = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        raw[i, i] = self_scores[i]
        for j in range(i + 1, n):
            s = smith_waterman(interval_seqs[i], interval_seqs[j], match, mismatch, gap)
            raw[i, j] = raw[j, i] = s
    norm = raw / np.sqrt(np.outer(self_scores, self_scores))
    return np.clip(norm, 0.0, 1.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--piece", required=True)
    parser.add_argument("--beat_len", type=_parse_beat_len_arg, default=1.0)
    parser.add_argument("--beat_step", type=_parse_beat_len_arg, default=None)
    parser.add_argument("--bar_len", type=int, default=None)
    parser.add_argument("--min_fraction", type=float, default=0.3)
    parser.add_argument("--cluster-method", choices=["average", "complete", "ward", "affinity"], default="average")
    parser.add_argument("--threshold", default="auto",
                         help="'auto' (Otsu on the SW similarity distribution) or a float")
    parser.add_argument("--match", type=int, default=2)
    parser.add_argument("--mismatch", type=int, default=-1)
    parser.add_argument("--gap", type=int, default=-1)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"\nLoading URPattern piece: {args.piece}")
    piece_dict = load_piece(args.piece)
    piece_dict = drop_pickup_measure(piece_dict)
    note_to_motif = load_annotations(args.piece)

    if args.bar_len is not None:
        windows = make_windows(piece_dict, bar_len=args.bar_len)
        window_tag = f"{args.bar_len}bar"
    else:
        windows = make_beat_windows(piece_dict, beat_len=args.beat_len, step=args.beat_step)
        sliding = args.beat_step is not None and args.beat_step != args.beat_len
        window_tag = f"{args.beat_len}beat" + ("_sliding" if sliding else "")
    window_bars = [b for b, _ in windows]
    window_snippets = [s for _, s in windows]
    print(f"  {window_tag} windows: {len(windows)}")

    motif_labels = np.array([dominant_motif(s, note_to_motif, args.min_fraction) for s in window_snippets])
    labeled = [i for i, ml in enumerate(motif_labels) if ml >= 0]
    print(f"  Windows with dominant motif: {len(labeled)}/{len(windows)}")

    interval_seqs = [window_pitch_intervals(s) for s in window_snippets]
    print("  Computing Smith-Waterman pairwise similarity "
          f"(match={args.match} mismatch={args.mismatch} gap={args.gap})...")
    sim = sw_similarity_matrix(interval_seqs, args.match, args.mismatch, args.gap)

    if args.cluster_method == "affinity":
        cluster_labels = affinity_propagation_cluster(sim)
        threshold_used = None
    else:
        threshold = auto_threshold(sim) if args.threshold == "auto" else float(args.threshold)
        cluster_labels = cluster_windows(sim, threshold, linkage_method=args.cluster_method)
        threshold_used = threshold

    report_path = os.path.join(args.output_dir, f"{args.piece}_{window_tag}_smith_waterman_report.txt")
    with open(report_path, "w") as f:
        f.write(f"Smith-Waterman Motif Eval: {args.piece}  ({window_tag} windows)\n")
        f.write(f"match={args.match} mismatch={args.mismatch} gap={args.gap}  "
                f"cluster-method={args.cluster_method}"
                + (f"  threshold={threshold_used:.4f}\n" if threshold_used is not None else "\n"))
        f.write("[smith_waterman]\n")
        if len(labeled) >= 2:
            true = [motif_labels[i] for i in labeled]
            pred = [cluster_labels[i] for i in labeled]
            ari = adjusted_rand_score(true, pred)
            f.write(f"  ARI (clusters vs true motifs): {ari:+.4f}\n")
            pw = pairwise_classification_metrics(true, pred)
            f.write(f"  Pairwise precision={pw['precision']:.4f} recall={pw['recall']:.4f} "
                    f"F1={pw['f1']:.4f} (tp={pw['tp']} fp={pw['fp']} fn={pw['fn']} tn={pw['tn']})\n")
            retr_rows, n_discovered, k_true = retrieval_metrics(list(motif_labels), list(cluster_labels))
            f.write(f"  Top-{k_true} retrieval: {n_discovered}/{k_true} true motifs discovered\n")
            for r in retr_rows:
                motif_str = f"motif {r['matched_motif']+1}" if r["matched_motif"] is not None else "no match"
                f.write(f"    #{r['rank']} cluster {r['cluster']} (size={r['size']}): "
                        f"{motif_str} precision={r['precision']:.2f} recall={r['recall']:.2f}\n")
            macro_rows, macro = macro_cluster_classification_metrics(list(motif_labels), list(cluster_labels))
            f.write(f"  Macro (per-true-motif) precision={macro['precision']:.4f} "
                    f"recall={macro['recall']:.4f} F1={macro['f1']:.4f}\n")
            for r in macro_rows:
                f.write(f"    motif {r['motif']+1} -> cluster {r['matched_cluster']}: "
                        f"precision={r['precision']:.2f} recall={r['recall']:.2f} F1={r['f1']:.2f}\n")
        f.write("\n  Window  TrueMotif  Cluster\n")
        for bar, ml, cl in zip(window_bars, motif_labels, cluster_labels):
            f.write(f"  {str(bar):>8}  {ml if ml>=0 else '-':>9}  {cl:>7}\n")
    print(f"  wrote {report_path}")

    label = "smith_waterman"
    heatmap_path = os.path.join(args.output_dir, f"{args.piece}_{window_tag}_{label}.png")
    plot_sw_heatmap(sim, window_bars, list(motif_labels),
                    f"{args.piece} — {label} ({window_tag})", heatmap_path)
    print(f"  wrote {heatmap_path}")

    map_path = os.path.join(args.output_dir, f"pattern_map_{args.piece}_{window_tag}_{label}.png")
    window_spans = [window_span(s) for s in window_snippets]
    runs = true_motif_runs(piece_dict, note_to_motif)
    plot_pattern_timeline(window_spans, list(motif_labels), list(cluster_labels), piece_dict,
                           args.piece, window_tag, label, map_path, true_runs=runs)
    print(f"  wrote {map_path}")


if __name__ == "__main__":
    main()
