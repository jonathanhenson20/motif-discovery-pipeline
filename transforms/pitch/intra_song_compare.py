"""
intra_song_compare.py

Side-by-side heatmap comparison of pretrain vs contrastive intra-song similarity.
Uses stretched colormap (vmin/vmax = actual data range) to make differences visible.

Usage:
    python intra_song_compare.py \
        --pretrain_dir   ~/transformations/results/4bar_slide \
        --contrastive_dir ~/transformations/results/contrastive/4bar_slide \
        --output_dir     ~/transformations/results/intra_song_cluster \
        --songs bachchorales__BC001 pop909cl__001
"""

import os
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def cosine_sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


def bar_index(song_id):
    # format: {song}__bar{NNN}
    parts = song_id.rsplit("__bar", 1)
    return int(parts[1]) if len(parts) == 2 else 0


def load_windows(results_dir, song):
    d = os.path.expanduser(results_dir)
    embs = np.load(os.path.join(d, "embeddings.npy"))
    with open(os.path.join(d, "metadata.json")) as f:
        meta = json.load(f)
    windows = []
    for i, m in enumerate(meta):
        if m.get("song_id", "").startswith(song + "__bar") and m.get("transform") == "original":
            windows.append((bar_index(m["song_id"]), embs[i]))
    return sorted(windows)


def sim_matrix(windows):
    n = len(windows)
    mat = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            mat[i, j] = cosine_sim(windows[i][1], windows[j][1])
    return mat


def plot_comparison(song, pre_windows, cont_windows, output_path):
    pre_mat  = sim_matrix(pre_windows)
    cont_mat = sim_matrix(cont_windows)

    pre_bars  = [w[0] for w in pre_windows]
    cont_bars = [w[0] for w in cont_windows]

    # shared color range: stretch to actual data range for maximum contrast
    vmin = min(pre_mat.min(), cont_mat.min())
    vmax = 1.0

    fig, axes = plt.subplots(1, 2, figsize=(16, max(6, len(pre_bars) * 0.22 + 2)))
    fig.suptitle(f"Intra-song similarity: {song.split('__', 1)[-1]}  "
                 f"[color range {vmin:.3f}–{vmax:.3f}]",
                 fontsize=11, fontweight="bold")

    for ax, mat, bars, title in [
        (axes[0], pre_mat,  pre_bars,  "Pretrain"),
        (axes[1], cont_mat, cont_bars, "Contrastive"),
    ]:
        im = ax.imshow(mat, vmin=vmin, vmax=vmax, cmap="YlOrRd", aspect="auto")
        plt.colorbar(im, ax=ax, shrink=0.8, label="Cosine Similarity")
        ax.set_xticks(range(len(bars)))
        ax.set_yticks(range(len(bars)))
        ax.set_xticklabels([f"b{b}" for b in bars], rotation=90, fontsize=6)
        ax.set_yticklabels([f"b{b}" for b in bars], fontsize=6)
        ax.set_title(title, fontsize=10, fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrain_dir",    required=True)
    parser.add_argument("--contrastive_dir", required=True)
    parser.add_argument("--output_dir",      required=True)
    parser.add_argument("--songs",           nargs="+", required=True)
    args = parser.parse_args()

    os.makedirs(os.path.expanduser(args.output_dir), exist_ok=True)

    for song in args.songs:
        pre_w  = load_windows(args.pretrain_dir,    song)
        cont_w = load_windows(args.contrastive_dir, song)
        if len(pre_w) < 3 or len(cont_w) < 3:
            print(f"[{song}] not enough windows, skipping.")
            continue
        out = os.path.join(os.path.expanduser(args.output_dir),
                           f"{song}_compare.png")
        plot_comparison(song, pre_w, cont_w, out)


if __name__ == "__main__":
    main()
