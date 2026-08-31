"""
tsne_before_after.py

Side-by-side tSNE visualization of pre-computed embeddings from two checkpoints
(pretrained vs contrastive) using saved embeddings.npy + metadata.json.
No GPU or model loading required.

Color = dataset, Marker = song identity.

Usage:
    python tsne_before_after.py \\
        --pretrain_dir    ~/transformations/results/4bar_slide \\
        --contrastive_dir ~/transformations/results/contrastive/4bar_slide \\
        --output          ~/transformations/results/tsne_before_after_4bar.png
"""

import os
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.manifold import TSNE


DATASET_COLORS = {
    "bachchorales": "#1f77b4",
    "barbershop":   "#ff7f0e",
    "bimmuda":      "#2ca02c",
    "cmad":         "#d62728",
    "melodyhub":    "#9467bd",
    "pop909cl":     "#8c564b",
    "urmp":         "#e377c2",
}
TRANSFORM_MARKERS = {
    "original":     "o",
    "sp_pt":        "s",
    "ci":           "^",
    "invert":       "^",
    "di":           "D",
    "di_simple":    "D",
    "retrograde":   "v",
    "pa":           "P",
    "pa_tt":        "X",
    "pa_tt_simple": "X",
}
SONG_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "h", "p", "<", ">"]


def load_results(results_dir):
    d = os.path.expanduser(results_dir)
    embs = np.load(os.path.join(d, "embeddings.npy"))
    with open(os.path.join(d, "metadata.json")) as f:
        meta = json.load(f)
    return embs, meta


def base_song(song_id):
    parts = song_id.rsplit("__bar", 1)
    if len(parts) == 2 and parts[1].isdigit():
        return parts[0]
    return song_id


def dataset_of(song_id):
    return song_id.split("__")[0] if "__" in song_id else "unknown"


def plot_panel(ax, pts, metadata, song_to_marker, title, mode="song"):
    """
    mode='song'      : color by dataset, shape by song
    mode='transform' : color by dataset, shape by transform
    """
    for i, (x, y) in enumerate(pts):
        m = metadata[i]
        sid = base_song(m["song_id"])
        ds  = dataset_of(m["song_id"])
        color = DATASET_COLORS.get(ds, "#7f7f7f")
        if mode == "transform":
            marker = TRANSFORM_MARKERS.get(m["transform"], "o")
        else:
            marker = song_to_marker.get(sid, "o")
        ax.scatter(x, y, c=color, marker=marker, s=55, alpha=0.80,
                   edgecolors="white", linewidths=0.3, zorder=3)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("tSNE-1", fontsize=9)
    ax.set_ylabel("tSNE-2", fontsize=9)
    ax.tick_params(labelsize=7)
    ax.set_aspect("equal", "datalim")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrain_dir",    required=True)
    parser.add_argument("--contrastive_dir", required=True)
    parser.add_argument("--output",          required=True)
    parser.add_argument("--mode", default="song",
                        choices=["song", "transform"],
                        help="How to assign markers (default: song)")
    parser.add_argument("--perplexity", type=int, default=None)
    args = parser.parse_args()

    print("Loading pretrained embeddings ...")
    pre_embs, pre_meta = load_results(args.pretrain_dir)
    print(f"  {len(pre_embs)} embeddings")

    print("Loading contrastive embeddings ...")
    cont_embs, cont_meta = load_results(args.contrastive_dir)
    print(f"  {len(cont_embs)} embeddings")

    # Build song → marker mapping from the combined set
    all_songs = sorted(set(
        base_song(m["song_id"]) for m in pre_meta + cont_meta))
    song_to_marker = {s: SONG_MARKERS[i % len(SONG_MARKERS)]
                      for i, s in enumerate(all_songs)}
    ds_set = sorted(set(dataset_of(s) for s in all_songs))

    # Fit tSNE jointly so axes are comparable
    perp = args.perplexity or min(15, len(pre_embs) - 1)
    print(f"\nRunning tSNE (perplexity={perp}) on {len(pre_embs) + len(cont_embs)} points ...")
    combined_2d = TSNE(n_components=2, random_state=42, perplexity=perp).fit_transform(
        np.vstack([pre_embs, cont_embs]))
    pre_2d  = combined_2d[:len(pre_embs)]
    cont_2d = combined_2d[len(pre_embs):]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 7))
    fig.suptitle("PatternGraph — 4-bar Sliding Window Embeddings\n"
                 "Color = dataset  ·  Marker = song  ·  tSNE fitted jointly",
                 fontsize=12, fontweight="bold")
    fig.subplots_adjust(bottom=0.18, wspace=0.3)

    plot_panel(ax1, pre_2d,  pre_meta,  song_to_marker, "Pretrained",  args.mode)
    plot_panel(ax2, cont_2d, cont_meta, song_to_marker, "Contrastive", args.mode)

    # Dataset color legend (bottom-left)
    ds_handles = [mpatches.Patch(color=DATASET_COLORS.get(ds, "#7f7f7f"), label=ds)
                  for ds in ds_set]
    fig.legend(handles=ds_handles, title="Dataset",
               loc="lower left", bbox_to_anchor=(0.01, 0.01),
               fontsize=8, title_fontsize=9, ncol=2, framealpha=0.9)

    # Transform or song marker legend (bottom-right)
    if args.mode == "transform":
        marker_handles = [
            plt.Line2D([0], [0], marker=mk, color="gray", linestyle="None",
                       markersize=7, label=t)
            for t, mk in TRANSFORM_MARKERS.items()
        ]
        fig.legend(handles=marker_handles, title="Transform",
                   loc="lower right", bbox_to_anchor=(0.99, 0.01),
                   fontsize=7, title_fontsize=8, ncol=3, framealpha=0.9)
    else:
        # Show first N songs in legend to keep it readable
        shown = all_songs[:18]
        song_handles = [
            plt.Line2D([0], [0], marker=song_to_marker[s], color="gray",
                       linestyle="None", markersize=7, label=s.split("__", 1)[-1])
            for s in shown
        ]
        fig.legend(handles=song_handles, title="Song",
                   loc="lower right", bbox_to_anchor=(0.99, 0.01),
                   fontsize=6, title_fontsize=8, ncol=4, framealpha=0.9)

    out = os.path.expanduser(args.output)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
