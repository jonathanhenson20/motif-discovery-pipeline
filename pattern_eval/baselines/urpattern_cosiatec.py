#!/usr/bin/env python3
"""
urpattern_cosiatec.py

Embedding-based analog of SIA/SIATEC/COSIATEC (Meredith, Lemstrom, Wiggins)
for unsupervised motif discovery. SIA/SIATEC find EXACT repeats by grouping
points that share an exact translation (difference) vector; we don't have
that here (embeddings are continuous, not exact geometric coordinates), so
every step below is the same idea done "softly" with cosine similarity
instead of vector equality. COSIATEC's actual contribution over SIA/SIATEC
-- greedy, compression-driven pattern SELECTION -- is what makes this
different from every windowing approach tried before it (multiwidth+NMS,
best_subspan_trim, novelty-curve segmentation, all of which underperformed
the plain fixed non-overlapping beat-window baseline): the final set of
patterns comes out of a greedy argmax over compression score, not a single
global similarity cutoff applied to everything at once. The similarity
threshold below only gates which pairs are even considered as CANDIDATES;
it never directly decides what ends up in the final answer.

Pipeline:
  1. atomic windows (make_beat_windows) -- same granularity as the plain
     v9-style pipeline that has outperformed every windowing variant tried
     so far.
  2. span-embedding table: embed every contiguous run of 1..max_len atomic
     units, at every valid start position (build_merged_snippet +
     get_embedding, reused from urpattern_boundary_refine / urpattern_eval).
     Precomputing this table means growing/scoring below is pure lookup +
     cosine similarity, not more model forward passes.
  3. seed matching: pairwise centered cosine similarity between length-1
     spans >= threshold. Soft analog of SIA's "same difference vector".
  4. growing: extend each seed pair's length together (same length on both
     sides) as long as similarity holds, both spans still fit inside the
     piece, and they don't overlap each other. Soft analog of finding how
     far an exact repeat extends.
  5. aggregation: group grown occurrences by length, then connected
     components over pairwise similarity at that length -- merges
     transitive matches (SIATEC's equivalence-class step: if A~B and B~C
     were both found separately, they become one class covering all three).
  6. compression scoring + greedy select/remove/repeat (COSIATEC's core
     loop): score each pattern class by length * (occurrences - 1) --
     units of redundancy explained if you keep one canonical copy and
     mark the rest as repeats. Repeatedly take the best-scoring class
     using only still-unclaimed occurrences, mark those occurrences'
     atomic units claimed, recompute remaining scores, repeat until
     nothing scores above zero.

Usage:
    python urpattern_cosiatec.py --piece Bach-CelloSuite1-3Courante \
        --ckpt ~/contrastive/runs/40songs_1bar_v12/backbone_finetuned.ckpt \
        --out-dir ~/analysis_out/pattern_recognition/urpattern_cosiatec
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import os
import sys
import json
import argparse
from collections import Counter, defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import urpattern_eval as U
from urpattern_boundary_refine import build_merged_snippet, score_against_truth


def make_atomic_grid(piece_dict, unit_beats):
    """Evenly-spaced grid start times, unit_beats apart, covering the
    piece's full note range -- unlike make_beat_windows, does NOT drop
    positions for having too few notes. build_span_table needs index i to
    always mean real time t_min + i*unit_beats with no gaps (that's what
    makes "length in units" a reliable proxy for real beats, and what makes
    index-distance overlap checks correspond to real-time overlap);
    make_beat_windows' note-count filter breaks that guarantee -- confirmed
    on a real run at unit_beats=0.5: only 155 of an expected ~226 grid
    positions survived (31% silently dropped), corrupting compression
    scoring and overlap checks for every span that crossed a dropped
    position."""
    all_starts = []
    for m in piece_dict["measures"]:
        m_start = float(m["start"])
        for n in m["notes"]:
            all_starts.append(m_start + float(n["start"]))
    if not all_starts:
        return []
    t_min, t_max = min(all_starts), max(all_starts)
    grid = []
    t = t_min
    while t <= t_max:
        grid.append(t)
        t += unit_beats
    return grid


def build_span_table(model, piece_dict, window_starts, unit_beats, max_len, embed_pad=0.0):
    """Embeddings for every contiguous run of 1..max_len atomic units at
    every valid start index. Returns {(start_idx, length): raw_vector}.

    embed_pad (beats, default 0 = off): extra context pulled in on EACH side
    of a span ONLY for what the model sees when embedding it -- the (i, L)
    key and the real (start, end) used everywhere else (growth similarity
    thresholding happens on these embeddings too, length/overlap/scoring,
    and the final reported span) still refer to the true unpadded
    boundary. This is a much smaller-scale version of the whole-piece/large
    padded context tried earlier in the project and found to hurt -- kept
    intentionally tiny and opt-in here to test whether a SMALL amount
    (enough to avoid embedding a span that awkwardly starts/ends mid-note)
    helps without reintroducing that same problem."""
    n = len(window_starts)
    t_min = window_starts[0] if window_starts else 0.0
    t_max = (window_starts[-1] + unit_beats) if window_starts else 0.0
    table = {}
    for i in range(n):
        for L in range(1, max_len + 1):
            if i + L > n:
                break
            start = window_starts[i]
            end = window_starts[i + L - 1] + unit_beats
            embed_start = max(t_min, start - embed_pad)
            embed_end = min(t_max, end + embed_pad)
            snippet = build_merged_snippet(piece_dict, embed_start, embed_end)
            if not snippet["measures"][0]["notes"]:
                # a genuinely empty span (real rest, common at fine unit_beats
                # like 0.25) -- get_embedding/MidiGraphDataset hard-crashes on
                # zero notes (RuntimeError from an empty-tensor .min() call)
                # instead of returning None, so this has to be caught here,
                # before the model ever sees it, not after.
                continue
            emb = U.get_embedding(model, snippet)
            if emb is None:
                continue
            table[(i, L)] = emb
    return table


def center_table(table):
    vecs = np.array(list(table.values()))
    mean = vecs.mean(axis=0)
    return {k: v - mean for k, v in table.items()}


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-10 or nb < 1e-10:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def seed_pairs(table, n, threshold):
    pairs = []
    for i in range(n):
        vi = table.get((i, 1))
        if vi is None:
            continue
        for j in range(i + 1, n):
            vj = table.get((j, 1))
            if vj is None:
                continue
            s = cos(vi, vj)
            if s >= threshold:
                pairs.append((i, j, s))
    return pairs


def grow_pair(table, i, j, n, max_len, threshold):
    """Extend (i, j) together in length as far as similarity holds (both
    sides grow by the same amount, so they stay the same "shape"). Returns
    the final length L (>= 1)."""
    L = 1
    while True:
        L2 = L + 1
        if i + L2 > n or j + L2 > n or j < i + L2 or L2 > max_len:
            break
        vi, vj = table.get((i, L2)), table.get((j, L2))
        if vi is None or vj is None:
            break
        if cos(vi, vj) < threshold:
            break
        L = L2
    return L


def aggregate_pattern_classes(table, grown_pairs, threshold):
    """grown_pairs: [(i, j, L), ...]. Groups by L, then clusters the
    distinct spans of that length with the same average-linkage clustering
    urpattern_eval.py's own cluster_windows uses -- NOT naive connected
    components (union-find over any pairwise link above threshold). Plain
    connected components chains: A~B and B~C merges A/B/C into one class
    even if A and C share no real similarity, and on a real smoke test this
    collapsed nearly the WHOLE PIECE's length-1 spans into one trivial
    class that then won greedy selection outright just by raw occurrence
    count (107 non-overlapping 1-unit "occurrences" beats any real,
    specific pattern). Average-linkage requires the AVERAGE similarity
    within a merged group to clear the threshold, not just one link in a
    chain, which is far more resistant to this failure mode."""
    by_length = defaultdict(set)
    for i, j, L in grown_pairs:
        by_length[L].add(i)
        by_length[L].add(j)

    classes = []
    for L, starts in by_length.items():
        starts = sorted(s for s in starts if (s, L) in table)
        if len(starts) < 2:
            continue
        vecs = np.array([table[(s, L)] for s in starts])
        sim = U.cosine_sim_matrix(vecs)
        dist = np.clip(1.0 - sim, 0, None)
        np.fill_diagonal(dist, 0)
        condensed = squareform(dist, checks=False)
        Z = linkage(condensed, method="average")
        labels = fcluster(Z, t=1.0 - threshold, criterion="distance")

        groups = defaultdict(list)
        for s, lab in zip(starts, labels):
            groups[lab].append(s)
        for members in groups.values():
            if len(members) >= 2:
                classes.append({"length": L, "starts": sorted(members)})
    return classes


def _dedupe_overlaps(starts, L):
    """Greedy interval scheduling: keep starts in ascending order, dropping
    any that overlap the last kept one. Needed because aggregate_pattern_classes
    can transitively merge two spans that overlap each other in time (they
    never get a direct edge -- overlapping pairs are skipped -- but both can
    still land in the same connected component via a third span that's
    non-overlapping-similar to each). Without this, greedy_select would
    "claim" overlapping occurrences as if they were separate, inflating both
    the compression score and the reported coverage past 100%."""
    kept = []
    last_end = -1
    for s in sorted(starts):
        if s >= last_end:
            kept.append(s)
            last_end = s + L
    return kept


def greedy_select(classes, n, min_len=1):
    """COSIATEC's core loop. Repeatedly take the pattern class with the
    highest compression score (length * (unclaimed_occurrences - 1))
    computed against only still-unclaimed, mutually non-overlapping
    occurrences, claim those occurrences' atomic units, and repeat until
    nothing scores > 0.

    min_len (in atomic units, default 1 = no filtering): classes shorter
    than this are never eligible to be selected, no matter how many
    occurrences they rack up. Needed because very short atomic units carry
    almost no distinguishing content (confirmed on a real run at
    unit_beats=0.25: length-1 spans are often a single note, so "matches"
    there are really just coincidental same-pitch notes -- there were
    enough of them, ~50-100 raw occurrences each, to out-score every
    genuine multi-note pattern and take over the entire selected output).
    This directly blocks that failure mode instead of hoping max_len alone
    (which only bounds the top end) is enough."""
    claimed = np.zeros(n, dtype=bool)
    selected = []
    remaining = [dict(c) for c in classes if c["length"] >= min_len]

    while True:
        best, best_score, best_unclaimed = None, 0, None
        for c in remaining:
            L = c["length"]
            unclaimed = [s for s in c["starts"] if not claimed[s:s + L].any()]
            unclaimed = _dedupe_overlaps(unclaimed, L)
            score = L * (len(unclaimed) - 1) if len(unclaimed) >= 2 else 0
            if score > best_score:
                best, best_score, best_unclaimed = c, score, unclaimed
        if best is None:
            break
        for s in best_unclaimed:
            claimed[s:s + best["length"]] = True
        selected.append({"length": best["length"], "starts": best_unclaimed, "score": best_score})
        remaining.remove(best)
    return selected


def spans_from_selection(selected, window_starts, unit_beats):
    occurrences = []
    for pid, c in enumerate(selected):
        for s in c["starts"]:
            start = window_starts[s]
            end = window_starts[s + c["length"] - 1] + unit_beats
            occurrences.append({"pattern_id": pid, "span": (start, end), "length_units": c["length"]})
    return occurrences


def plot_cosiatec(piece_name, true_runs, occurrences, window_starts, unit_beats, out_path):
    """Two-row timeline: true motif spans on top, discovered pattern spans
    below. Colors are matched between rows (a pattern that clearly
    corresponds to a real motif gets that motif's color) using the same
    U._match_colors + fig.add_artist two-legend convention urpattern_eval.py
    and urpattern_boundary_refine.py already use -- an earlier version of
    this plot assigned each row's colors independently (no relationship
    between them at all) and had no legend for either row, which made it
    impossible to read which color meant what."""
    if not window_starts or not occurrences:
        return
    t_min, t_max = window_starts[0], window_starts[-1] + unit_beats

    combined_motif_labels, combined_pattern_labels = [], []
    for o in occurrences:
        s, e = o["span"]
        best_overlap, best_label = 0.0, -1
        for ts, te, l in true_runs:
            ov = max(0.0, min(e, te) - max(s, ts))
            if ov > best_overlap:
                best_overlap, best_label = ov, l
        combined_motif_labels.append(best_label)
        combined_pattern_labels.append(o["pattern_id"])
    extra_motif_labels = [l for _, _, l in true_runs]
    motif_colors, pattern_colors, pattern_to_matched_motif = U._match_colors(
        combined_motif_labels, combined_pattern_labels, extra_motif_labels=extra_motif_labels)

    fig, axes = plt.subplots(2, 1, figsize=(max(10, len(window_starts) * 0.15), 3), sharex=True)

    for s, e, label in true_runs:
        axes[0].barh(0, e - s, left=s, height=0.8, color=motif_colors.get(label, "#dddddd"),
                     edgecolor="black", linewidth=0.3)
    axes[0].set_yticks([])
    axes[0].set_ylabel("true motif", rotation=0, ha="right", va="center", fontsize=9)

    for o in occurrences:
        s, e = o["span"]
        axes[1].barh(0, e - s, left=s, height=0.8, color=pattern_colors.get(o["pattern_id"], "#999999"),
                     edgecolor="black", linewidth=0.3)
    axes[1].set_yticks([])
    axes[1].set_ylabel("cosiatec\npattern", rotation=0, ha="right", va="center", fontsize=9)
    axes[1].set_xlabel("beat")
    axes[1].set_xlim(t_min, t_max)

    fig.suptitle(f"{piece_name} -- COSIATEC-style discovery", fontweight="bold")

    motif_handles = [mpatches.Patch(color=c, label=f"motif {m + 1}" if m >= 0 else "unannotated")
                      for m, c in sorted(motif_colors.items())]
    motif_legend = fig.legend(handles=motif_handles, loc="lower center", bbox_to_anchor=(0.5, -0.05),
                               ncol=min(8, len(motif_handles)), fontsize=7, title="true motif")
    fig.add_artist(motif_legend)

    pattern_handles = [
        mpatches.Patch(color=c, label=(f"pattern {pid} (= motif {pattern_to_matched_motif[pid] + 1})"
                                        if pid in pattern_to_matched_motif else f"pattern {pid}"))
        for pid, c in sorted(pattern_colors.items())
    ]
    fig.legend(handles=pattern_handles, loc="lower center", bbox_to_anchor=(0.5, -0.15),
               ncol=min(6, len(pattern_handles)), fontsize=7, title="cosiatec pattern")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved plot -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--piece", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ckpt-label", default=None)
    ap.add_argument("--unit-beats", type=float, default=1.0)
    ap.add_argument("--max-len", type=int, default=8, help="max pattern length, in atomic units")
    ap.add_argument("--min-len", type=int, default=1,
                     help="min pattern length, in atomic units, eligible to be SELECTED (default 1 = "
                          "no filtering). Classes shorter than this can still form during growth/"
                          "aggregation but can never win greedy selection.")
    ap.add_argument("--embed-pad", type=float, default=0.0,
                     help="beats of extra context on each side ONLY for what the model sees when "
                          "embedding a span -- reported/scored boundaries are unaffected. 0 (default) = off.")
    ap.add_argument("--seed-threshold", default="auto", type=U._parse_threshold_arg)
    ap.add_argument("--out-dir", default=_os.path.join(_P.HOME_ANALYSIS_OUT, "pattern_recognition/urpattern_cosiatec"))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_label = args.ckpt_label or os.path.basename(os.path.dirname(os.path.abspath(args.ckpt)))

    piece_dict = U.load_piece(args.piece)
    piece_dict = U.drop_pickup_measure(piece_dict)
    note_to_motif = U.load_annotations(args.piece)
    true_runs = U.true_motif_runs(piece_dict, note_to_motif)
    # true_motif_runs tiles the WHOLE piece including unannotated stretches
    # (label=-1); score_against_truth ignores the label, so scoring against
    # unfiltered true_runs lets IoU count matches against background filler.
    scoring_true_runs = [(s, e, l) for s, e, l in true_runs if l != -1]

    window_starts = make_atomic_grid(piece_dict, args.unit_beats)
    n = len(window_starts)
    print(f"  {n} atomic {args.unit_beats}-beat grid positions (no note-count filtering)", flush=True)
    if n < 2:
        print("  not enough windows, aborting")
        return

    model = U.load_model(args.ckpt)

    print(f"  building span-embedding table (up to {args.max_len} units)...", flush=True)
    table = build_span_table(model, piece_dict, window_starts, args.unit_beats, args.max_len,
                              embed_pad=args.embed_pad)
    table = center_table(table)
    print(f"  {len(table)} span embeddings", flush=True)

    length1 = np.array([table[(i, 1)] for i in range(n) if (i, 1) in table])
    threshold = args.seed_threshold
    if threshold == "auto":
        threshold = U.auto_threshold(U.cosine_sim_matrix(length1))
    print(f"  seed/grow threshold: {threshold:.4f}", flush=True)

    pairs = seed_pairs(table, n, threshold)
    print(f"  {len(pairs)} seed pairs", flush=True)

    grown = [(i, j, grow_pair(table, i, j, n, args.max_len, threshold)) for i, j, _ in pairs]
    length_counts = Counter(L for _, _, L in grown)
    print(f"  grown length distribution: {dict(sorted(length_counts.items()))}", flush=True)

    classes = aggregate_pattern_classes(table, grown, threshold)
    print(f"  {len(classes)} pattern classes (length, n_occurrences): "
          f"{[(c['length'], len(c['starts'])) for c in classes]}", flush=True)

    selected = greedy_select(classes, n, min_len=args.min_len)
    print(f"  {len(selected)} patterns selected by greedy compression", flush=True)
    for pid, c in enumerate(selected):
        print(f"    pattern {pid}: length={c['length']} units, "
              f"{len(c['starts'])} occurrences, score={c['score']}")

    occurrences = spans_from_selection(selected, window_starts, args.unit_beats)
    coverage = sum(o["span"][1] - o["span"][0] for o in occurrences)
    piece_span = (window_starts[-1] + args.unit_beats - window_starts[0]) if window_starts else 0
    if piece_span:
        print(f"  coverage: {coverage:.1f}/{piece_span:.1f} beats ({100 * coverage / piece_span:.1f}%)", flush=True)

    mean_iou = score_against_truth(occurrences, "span", scoring_true_runs)
    print(f"  mean best-match IoU vs ground truth: {mean_iou:.4f}", flush=True)

    out_json = os.path.join(args.out_dir, f"cosiatec_{args.piece}_{ckpt_label}_{args.unit_beats}beat.json")
    with open(out_json, "w") as f:
        json.dump({
            "piece": args.piece, "ckpt_label": ckpt_label, "unit_beats": args.unit_beats,
            "max_len": args.max_len, "threshold": threshold, "mean_iou": mean_iou,
            "n_selected": len(selected), "coverage_beats": coverage, "piece_span_beats": piece_span,
            "occurrences": [{"pattern_id": o["pattern_id"], "start": o["span"][0], "end": o["span"][1]}
                            for o in occurrences],
        }, f, indent=2)
    print(f"  Saved -> {out_json}")

    plot_cosiatec(args.piece, true_runs, occurrences, window_starts, args.unit_beats,
                  os.path.join(args.out_dir, f"cosiatec_{args.piece}_{ckpt_label}_{args.unit_beats}beat.png"))


if __name__ == "__main__":
    main()
