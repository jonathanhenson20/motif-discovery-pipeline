#!/usr/bin/env python3
"""
urpattern_extreme_pairs.py

Companion to urpattern_intra_inter_histogram.py -- that script only keeps
the aggregate intra/inter similarity DISTRIBUTIONS, discarding which window
pair each value came from. This recomputes the same centered-cosine
intra/inter values but keeps the (window i, window j) identity for each
one, then reports the most extreme cases by real time position:
  - lowest-similarity intra pairs: two occurrences of the SAME true motif
    that the model thinks look very DIFFERENT (false negatives)
  - highest-similarity inter pairs: two DIFFERENT true motifs that the
    model thinks look very SIMILAR (false positives)
These are the concrete cases worth looking at on the score/annotation
directly, rather than just knowing the aggregate gap is small.

Usage:
    python urpattern_extreme_pairs.py --piece Scriabin-op11no1 \
        --ckpt ~/contrastive/runs/40songs_1bar_v14/backbone_finetuned.ckpt \
        --top-n 10
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import os
import sys
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import urpattern_eval as U


def find_extreme_pairs(embeddings, part_motifs, center=True, top_n=10):
    """Same intra/inter pairing logic as urpattern_eval.evaluate(), but
    keeps (i, j, matched_labels) per value instead of discarding it."""
    if center:
        embeddings = embeddings - embeddings.mean(axis=0)
    sim = U.cosine_sim_matrix(embeddings)
    intra, inter = [], []
    n = len(embeddings)
    for i in range(n):
        for j in range(i + 1, n):
            for labels_i in part_motifs[i].values():
                for labels_j in part_motifs[j].values():
                    shared = labels_i & labels_j
                    if shared:
                        intra.append((float(sim[i, j]), i, j, shared))
                    else:
                        inter.append((float(sim[i, j]), i, j, labels_i, labels_j))
    intra.sort(key=lambda t: t[0])       # ascending -- lowest (worst) first
    inter.sort(key=lambda t: -t[0])      # descending -- highest (worst) first
    return intra[:top_n], inter[:top_n]


def describe_window(window_spans, i):
    s, e = window_spans[i]
    return f"beat {s:.1f}-{e:.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--piece", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--beat_len", type=float, default=1.0)
    ap.add_argument("--top-n", type=int, default=10)
    args = ap.parse_args()

    piece_dict = U.load_piece(args.piece)
    piece_dict = U.drop_pickup_measure(piece_dict)
    note_to_motif = U.load_annotations(args.piece)

    windows = U.make_beat_windows(piece_dict, beat_len=args.beat_len)
    window_snippets = [s for _, s in windows]
    window_spans = [U.window_span(s) for s in window_snippets]
    part_motifs = [U.dominant_motifs_per_part(s, note_to_motif) for s in window_snippets]

    model = U.load_model(args.ckpt)
    embeddings = np.array([U.get_embedding(model, s) for s in window_snippets])

    worst_intra, worst_inter = find_extreme_pairs(embeddings, part_motifs, top_n=args.top_n)

    print(f"\n  ===== {args.piece} -- lowest-similarity INTRA pairs (same motif, model thinks different) =====")
    for sim, i, j, shared in worst_intra:
        labels_str = ",".join(str(l + 1) for l in sorted(shared))
        print(f"    sim={sim:+.4f}  motif {labels_str}  window[{i}]={describe_window(window_spans, i)}"
              f"  vs  window[{j}]={describe_window(window_spans, j)}")

    print(f"\n  ===== {args.piece} -- highest-similarity INTER pairs (different motifs, model thinks same) =====")
    for sim, i, j, labels_i, labels_j in worst_inter:
        li = ",".join(str(l + 1) for l in sorted(labels_i)) or "none"
        lj = ",".join(str(l + 1) for l in sorted(labels_j)) or "none"
        print(f"    sim={sim:+.4f}  window[{i}]={describe_window(window_spans, i)} (motif {li})"
              f"  vs  window[{j}]={describe_window(window_spans, j)} (motif {lj})")


if __name__ == "__main__":
    main()
