#!/usr/bin/env python3
"""tSNE/UMAP of PatternGraph embeddings produced by extract_features.py.

Three panels:
  1. By transform type  — do transforms stay near their reference?
  2. By key mode        — does the model learn tonality?
  3. By piece (song)    — do motifs from the same song cluster together?

Usage:
  python viz_features.py --dataset cocopops --chunk-bars 2 --method tsne
"""

from __future__ import annotations
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(_os.path.join(_P.CONNOR_SCRATCH, "URPattern-Dataset"))
DATASETS = ("cocopops", "essen", "nottingham")
# "frag" (compound) and "sr" (identity; sits on "ref") excluded.
TRANSFORM_ORDER = ["ref", "rt_aug", "rt_dim", "ra", "raoff"]
# Distinct marker per transform so the by-transform panel survives color overlap
# and grayscale printing (color still encodes the same info redundantly).
TRANSFORM_MARKERS = {"ref": "*", "rt_aug": "^", "rt_dim": "v",
                     "ra": "s", "raoff": "D"}


def load(dataset, chunk_bars, feat_dir):
    root = feat_dir / f"{dataset}_{chunk_bars}bar"
    if not root.exists():
        # fall back to old flat layout (chunk_bars=1 runs from before the rename)
        root = feat_dir / dataset
    emb = np.load(root / "embeddings.npy")
    meta = []
    with (root / "meta.tsv").open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            meta.append(row)
    return emb, meta, root


def project(emb, method, seed):
    n = emb.shape[0]
    if method == "umap":
        try:
            import umap
            return umap.UMAP(n_components=2, random_state=seed).fit_transform(emb)
        except Exception as e:
            print(f"  UMAP unavailable ({e}); falling back to tSNE")
    from sklearn.manifold import TSNE
    perplexity = max(5, min(30, (n - 1) // 3))
    return TSNE(n_components=2, perplexity=perplexity, init="pca",
                random_state=seed).fit_transform(emb)


def scatter_by(ax, xy, labels, order=None, title="", max_legend=20, markers=None):
    cats = order or sorted(set(labels))
    # Trim label list if too many categories (keep first max_legend for legend).
    cmap = plt.get_cmap("tab20")
    for i, c in enumerate(cats):
        idx = [j for j, l in enumerate(labels) if l == c]
        if not idx:
            continue
        show_label = str(c) if i < max_legend else "_nolegend_"
        mk = (markers or {}).get(c, "o")
        ax.scatter(xy[idx, 0], xy[idx, 1], s=18, alpha=0.75,
                   color=cmap(i % 20), marker=mk, label=show_label,
                   edgecolor="none")
    ax.set_title(title, fontsize=10)
    if len(cats) <= max_legend:
        ax.legend(fontsize=8, markerscale=1.6, loc="best", framealpha=0.85)
    ax.set_xticks([]); ax.set_yticks([])


def piece_scatter(ax, xy, piece_names, title="", max_legend=15):
    """Scatter colored by piece name, with cluster centroid stars.

    With hundreds of pieces a full legend is illegible, so we label only the
    `max_legend` pieces that contribute the most points; the rest stay colored
    but unlabeled.
    """
    piece_names = np.array(piece_names)
    uniq, counts = np.unique(piece_names, return_counts=True)
    # Largest pieces first so the legend names the most prominent clusters.
    uniq = uniq[np.argsort(-counts)]
    top = set(uniq[:max_legend].tolist())
    cmap = plt.get_cmap("tab20")
    for i, piece in enumerate(uniq):
        idx = np.where(piece_names == piece)[0]
        col = cmap(i % 20)
        cx, cy = xy[idx, 0].mean(), xy[idx, 1].mean()
        for j in idx:
            ax.plot([cx, xy[j, 0]], [cy, xy[j, 1]],
                    color=col, alpha=0.2, linewidth=0.6, zorder=1)
        short = piece[:25] + "…" if len(piece) > 25 else piece
        label = short if piece in top else "_nolegend_"
        ax.scatter(xy[idx, 0], xy[idx, 1], s=14, alpha=0.8,
                   color=col, label=label, zorder=2)
        ax.scatter([cx], [cy], s=80, color=col, marker="*",
                   edgecolor="black", linewidth=0.4, zorder=3)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=6, markerscale=1.2, loc="best",
              title=f"top {len(top)} pieces by #points")
    ax.set_xticks([]); ax.set_yticks([])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--chunk-bars", type=int, default=1, choices=[1, 2, 4, 8])
    parser.add_argument("--method", default="tsne", choices=["tsne", "umap"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--feat-dir", type=Path, default=BASE / "features")
    args = parser.parse_args()

    emb, meta, root = load(args.dataset, args.chunk_bars, args.feat_dir)
    xy = project(emb, args.method, args.seed)

    transforms = [m["transform"] for m in meta]
    modes = [m.get("mode", "?") or "?" for m in meta]
    # Only piece name for the "ref" transform rows to avoid clutter; other
    # transforms share the same piece as their ref but add scatter noise.
    piece_names_all = [m["piece_name"] for m in meta]
    # For the by-piece panel, show all points but color by piece.
    ref_mask = np.array([t == "ref" for t in transforms])

    fig, axes = plt.subplots(1, 3, figsize=(22, 7))
    scatter_by(axes[0], xy, transforms, order=TRANSFORM_ORDER,
               markers=TRANSFORM_MARKERS,
               title=f"{args.dataset} ({args.chunk_bars}-bar): by transform")
    scatter_by(axes[1], xy, modes, order=["major", "minor"],
               title=f"{args.dataset} ({args.chunk_bars}-bar): by key mode")
    # By-piece: show only ref variants for clarity (one dot per pattern per song).
    xy_ref = xy[ref_mask]
    pieces_ref = [piece_names_all[j] for j in np.where(ref_mask)[0]]
    piece_scatter(axes[2], xy_ref, pieces_ref,
                  title=f"{args.dataset} ({args.chunk_bars}-bar): by piece (ref only)\n"
                        f"star = centroid; tighter spokes = stronger within-song clustering")

    fig.tight_layout()
    out = root / f"{args.method}_{args.dataset}_{args.chunk_bars}bar.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"[{args.dataset}] {emb.shape[0]} points -> {out}")

    # Also compute a simple within-vs-between piece similarity as a scalar metric.
    from sklearn.metrics.pairwise import cosine_similarity
    ref_emb = emb[ref_mask]
    ref_pieces = np.array(pieces_ref)
    sims = cosine_similarity(ref_emb)
    within, between = [], []
    for i in range(len(ref_emb)):
        for j in range(i + 1, len(ref_emb)):
            if ref_pieces[i] == ref_pieces[j]:
                within.append(sims[i, j])
            else:
                between.append(sims[i, j])
    if within and between:
        print(f"  within-song cosine sim:   {np.mean(within):.3f} ± {np.std(within):.3f} "
              f"(n={len(within)})")
        print(f"  between-song cosine sim:  {np.mean(between):.3f} ± {np.std(between):.3f} "
              f"(n={len(between)})")


if __name__ == "__main__":
    main()
