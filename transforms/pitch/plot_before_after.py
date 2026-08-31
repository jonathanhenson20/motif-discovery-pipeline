"""
plot_before_after.py

Side-by-side tSNE comparison of epoch39 (before) vs contrastive (after)
embeddings on sliding window snippets.

Usage:
    python plot_before_after.py \
        --before ~/transformations/results/4bar_slide \
        --after  ~/transformations/results/contrastive/4bar_slide \
        --output ~/transformations/results/before_after_4bar.png \
        --n_songs 10
"""

import os
import sys
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pathlib import Path
from sklearn.manifold import TSNE
from collections import defaultdict


def load(results_dir):
    embeddings = np.load(os.path.join(results_dir, "embeddings.npy"))
    with open(os.path.join(results_dir, "metadata.json")) as f:
        metadata = json.load(f)
    return embeddings, metadata


def base_song_id(song_id):
    parts = song_id.rsplit("__bar", 1)
    return parts[0] if len(parts) == 2 and parts[1].isdigit() else song_id


def plot_panel(ax, X_2d, song_ids, transforms, title):
    unique_songs = sorted(set(song_ids))
    cmap = cm.get_cmap("tab20", len(unique_songs))
    song_color = {s: cmap(i) for i, s in enumerate(unique_songs)}

    for i, (x, y) in enumerate(X_2d):
        t = transforms[i]
        color = song_color[song_ids[i]]
        marker = "o" if t == "original" else "x"
        size = 60 if t == "original" else 30
        alpha = 0.9 if t == "original" else 0.5
        ax.scatter(x, y, c=[color], marker=marker, s=size,
                   alpha=alpha, linewidths=0.4,
                   edgecolors="white" if t == "original" else "none")

    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("tSNE-1", fontsize=9)
    ax.set_ylabel("tSNE-2", fontsize=9)
    ax.tick_params(labelsize=7)

    # legend: songs
    handles = [
        plt.Line2D([0], [0], marker="o", color="w",
                   markerfacecolor=song_color[s], markersize=7,
                   label=s.split("__")[-1])
        for s in unique_songs
    ]
    ax.legend(handles=handles, title="Song", bbox_to_anchor=(1.01, 1),
              loc="upper left", fontsize=6, title_fontsize=7, framealpha=0.9)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--before",  required=True)
    parser.add_argument("--after",   required=True)
    parser.add_argument("--output",  default=None)
    parser.add_argument("--n_songs", type=int, default=10)
    parser.add_argument("--dataset", default=None,
                        help="Filter to one dataset (e.g. bachchorales)")
    parser.add_argument("--seed",    type=int, default=42)
    args = parser.parse_args()

    before_dir = os.path.expanduser(args.before)
    after_dir  = os.path.expanduser(args.after)
    bar_len    = Path(before_dir).name  # e.g. "4bar_slide"

    output = os.path.expanduser(args.output) if args.output else \
             os.path.join(os.path.dirname(before_dir),
                          f"before_after_{bar_len}.png")

    # Load both
    emb_before, meta_before = load(before_dir)
    emb_after,  meta_after  = load(after_dir)

    # Filter by dataset if requested
    def filter_meta(emb, meta):
        if args.dataset:
            keep = [i for i, m in enumerate(meta)
                    if m["song_id"].startswith(args.dataset + "__")]
            return emb[keep], [meta[i] for i in keep]
        return emb, meta

    emb_before, meta_before = filter_meta(emb_before, meta_before)
    emb_after,  meta_after  = filter_meta(emb_after,  meta_after)

    # Pick n_songs randomly
    import random
    rng = random.Random(args.seed)
    all_songs = sorted({base_song_id(m["song_id"]) for m in meta_before
                        if m["transform"] == "original"})
    selected = set(rng.sample(all_songs, min(args.n_songs, len(all_songs))))

    def subset(emb, meta):
        keep = [i for i, m in enumerate(meta)
                if base_song_id(m["song_id"]) in selected]
        return emb[keep], [meta[i] for i in keep]

    emb_before, meta_before = subset(emb_before, meta_before)
    emb_after,  meta_after  = subset(emb_after,  meta_after)

    song_ids_before  = [base_song_id(m["song_id"]) for m in meta_before]
    transforms_before = [m["transform"] for m in meta_before]
    song_ids_after   = [base_song_id(m["song_id"]) for m in meta_after]
    transforms_after  = [m["transform"] for m in meta_after]

    # Run tSNE jointly so both panels share the same embedding space scale
    combined = np.vstack([emb_before, emb_after])
    perplexity = min(30, len(combined) // 3, len(combined) - 1)
    print(f"Running tSNE on {len(combined)} points (perplexity={perplexity})...")
    X_combined = TSNE(n_components=2, random_state=42,
                      perplexity=perplexity).fit_transform(combined)
    X_before = X_combined[:len(emb_before)]
    X_after  = X_combined[len(emb_before):]

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.subplots_adjust(right=0.82, wspace=0.4)

    plot_panel(axes[0], X_before, song_ids_before, transforms_before,
               f"Before contrastive — {bar_len}")
    plot_panel(axes[1], X_after,  song_ids_after,  transforms_after,
               f"After contrastive — {bar_len}")

    # Shared marker legend
    shape_handles = [
        plt.Line2D([0], [0], marker="o", color="gray", linestyle="None",
                   markersize=8, label="original"),
        plt.Line2D([0], [0], marker="x", color="gray", linestyle="None",
                   markersize=8, label="transformed"),
    ]
    fig.legend(handles=shape_handles, title="Type",
               loc="lower center", ncol=2, fontsize=9,
               title_fontsize=9, framealpha=0.9)

    fig.suptitle(f"PatternGraph embeddings: before vs after contrastive fine-tuning\n"
                 f"{bar_len}  |  {len(selected)} songs  |  ● original  ✕ transformed",
                 fontsize=11, fontweight="bold")

    plt.savefig(output, dpi=150, bbox_inches="tight")
    print(f"Saved → {output}")
    plt.close()


if __name__ == "__main__":
    main()
