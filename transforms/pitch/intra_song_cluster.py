"""
intra_song_cluster.py

For a few selected songs, cluster all 4-bar windows by cosine similarity to
find repeated melodic sections. Shows which bar positions share similar content,
which is the first step toward motif recurrence detection.

For each song:
  - Compute pairwise cosine similarity between all original-transform windows
  - Plot similarity heatmap (bars × bars) — bright off-diagonal = repeated section
  - Run agglomerative clustering and print which bars group together

Usage:
    python intra_song_cluster.py \\
        --results_dir ~/transformations/results/contrastive/4bar_slide \\
        --output_dir  ~/transformations/results/intra_song_cluster \\
        --songs bachchorales__BC001 pop909cl__001 \\
        --threshold 0.97
"""

import os
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import squareform


def cosine_sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


def load_results(results_dir):
    d = os.path.expanduser(results_dir)
    embs = np.load(os.path.join(d, "embeddings.npy"))
    with open(os.path.join(d, "metadata.json")) as f:
        meta = json.load(f)
    return embs, meta


def base_song(song_id):
    parts = song_id.rsplit("__bar", 1)
    return parts[0] if len(parts) == 2 and parts[1].isdigit() else song_id


def bar_index(song_id):
    parts = song_id.rsplit("__bar", 1)
    return int(parts[1]) if len(parts) == 2 and parts[1].isdigit() else -1


def get_song_windows(embeddings, metadata, song, transform="original"):
    """Return sorted list of (bar_idx, embedding) for one song."""
    windows = []
    for i, m in enumerate(metadata):
        if m["transform"] == transform and base_song(m["song_id"]) == song:
            windows.append((bar_index(m["song_id"]), embeddings[i]))
    return sorted(windows)


def compute_sim_matrix(windows):
    n = len(windows)
    mat = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            mat[i, j] = cosine_sim(windows[i][1], windows[j][1])
    return mat


def plot_song_analysis(song, windows, sim_mat, clusters, output_path):
    bars = [w[0] for w in windows]
    n = len(bars)

    fig, axes = plt.subplots(1, 2, figsize=(14, max(5, n * 0.22 + 2)),
                              gridspec_kw={"width_ratios": [2, 1]})
    fig.suptitle(f"Intra-song Clustering: {song.split('__', 1)[-1]}",
                 fontsize=11, fontweight="bold")

    # --- similarity heatmap ---
    ax = axes[0]
    im = ax.imshow(sim_mat, vmin=sim_mat.min(), vmax=1.0, cmap="YlOrRd",
                   aspect="auto")
    plt.colorbar(im, ax=ax, shrink=0.8, label="Cosine Similarity")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([f"b{b}" for b in bars], rotation=90, fontsize=6)
    ax.set_yticklabels([f"b{b}" for b in bars], fontsize=6)
    ax.set_title("Pairwise Cosine Similarity\n(bright off-diagonal = repeated section)",
                 fontsize=9)

    # --- cluster membership ---
    ax2 = axes[1]
    unique_clusters = sorted(set(clusters))
    cmap = plt.cm.get_cmap("tab10", max(len(unique_clusters), 1))
    for i, (bar, c) in enumerate(zip(bars, clusters)):
        color = cmap(unique_clusters.index(c))
        ax2.barh(i, 1, color=color, alpha=0.85, edgecolor="white")
        ax2.text(0.02, i, f"bar {bar:03d}  (cluster {c})",
                 va="center", fontsize=7, color="black")
    ax2.set_xlim(0, 1)
    ax2.set_yticks([])
    ax2.set_xticks([])
    ax2.set_title("Cluster Assignment", fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {output_path}")


def analyze_song(song, windows, threshold, out_dir, f_report):
    bars = [w[0] for w in windows]
    n = len(windows)

    if n < 3:
        msg = f"  {song}: only {n} windows, skipping."
        print(msg); f_report.write(msg + "\n")
        return

    sim_mat = compute_sim_matrix(windows)

    # agglomerative clustering on cosine distance (1 - sim)
    dist_mat = 1.0 - sim_mat
    np.fill_diagonal(dist_mat, 0.0)
    dist_mat = np.clip(dist_mat, 0, None)
    condensed = squareform(dist_mat, checks=False)
    Z = linkage(condensed, method="average")
    clusters = fcluster(Z, t=1.0 - threshold, criterion="distance")

    # report
    header = f"\n{'='*60}\nSong: {song}\n{'='*60}"
    print(header); f_report.write(header + "\n")

    unique_c = sorted(set(clusters))
    for c in unique_c:
        member_bars = [bars[i] for i, cl in enumerate(clusters) if cl == c]
        line = f"  Cluster {c:2d}: bars {member_bars}"
        print(line); f_report.write(line + "\n")

    # within-cluster vs between-cluster sim
    within, between = [], []
    for i in range(n):
        for j in range(i + 1, n):
            s = sim_mat[i, j]
            if clusters[i] == clusters[j]:
                within.append(s)
            else:
                between.append(s)

    if within:
        summary = (f"  Within-cluster sim:  {np.mean(within):.4f} ± {np.std(within):.4f}  (n={len(within)})\n"
                   f"  Between-cluster sim: {np.mean(between):.4f} ± {np.std(between):.4f}  (n={len(between)})")
        print(summary); f_report.write(summary + "\n")

    out_png = os.path.join(out_dir, f"{song.replace('/', '_')}_cluster.png")
    plot_song_analysis(song, windows, sim_mat, clusters, out_png)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", required=True)
    parser.add_argument("--output_dir",  required=True)
    parser.add_argument("--songs", nargs="+", default=None,
                        help="Base song IDs to analyze (default: first Bach + first pop909cl)")
    parser.add_argument("--threshold", type=float, default=0.97,
                        help="Cosine similarity threshold for clustering (default: 0.97)")
    args = parser.parse_args()

    out_dir = os.path.expanduser(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    print("Loading embeddings ...")
    embs, meta = load_results(args.results_dir)

    # discover available songs
    all_songs = sorted(set(
        base_song(m["song_id"]) for m in meta if m["transform"] == "original"))
    print(f"  Available songs: {all_songs}")

    if args.songs:
        songs = [s for s in args.songs if s in all_songs]
        if not songs:
            print("Warning: none of the requested songs found; using defaults.")
            songs = None
    else:
        songs = None

    if songs is None:
        bach = [s for s in all_songs if "bachchorales" in s]
        pop  = [s for s in all_songs if "pop909cl" in s]
        songs = (bach[:2] + pop[:1]) if bach else all_songs[:3]
    print(f"  Analyzing: {songs}")

    report_path = os.path.join(out_dir, "intra_song_cluster_report.txt")
    with open(report_path, "w") as f_report:
        for song in songs:
            windows = get_song_windows(embs, meta, song)
            analyze_song(song, windows, args.threshold, out_dir, f_report)

    print(f"\nReport saved → {report_path}")
    print("All done.")


if __name__ == "__main__":
    main()
