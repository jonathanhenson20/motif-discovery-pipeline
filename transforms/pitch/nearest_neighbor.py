"""
nearest_neighbor.py

For each original-transform window in a set of query songs, find the top-k
most similar windows from all OTHER songs (using pre-computed embeddings).

Outputs:
  - nearest_neighbor_report.txt   — text table of query → top-k matches
  - nearest_neighbor_plot.png     — heatmap of cross-song similarity matrix

Usage:
    python nearest_neighbor.py \\
        --results_dir ~/transformations/results/contrastive/4bar_slide \\
        --output_dir  ~/transformations/results/nearest_neighbor \\
        --query_songs bachchorales__BC001 bachchorales__BC002 \\
        --top_k 5
"""

import os
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict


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


def dataset_of(song_id):
    return song_id.split("__")[0] if "__" in song_id else "unknown"


def build_index(embeddings, metadata, transform="original"):
    """Index: base_song -> list of (bar_idx, embedding)"""
    index = defaultdict(list)
    for i, m in enumerate(metadata):
        if m["transform"] == transform:
            song = base_song(m["song_id"])
            index[song].append((bar_index(m["song_id"]), embeddings[i]))
    return index


def nearest_neighbors(query_song, query_index, all_index, top_k=5):
    """
    For each bar window in query_song, find top_k most similar windows
    from all songs that are NOT the query song.
    Returns list of (query_bar, [(neighbor_song, neighbor_bar, sim), ...])
    """
    results = []
    for query_bar, query_emb in sorted(query_index[query_song]):
        candidates = []
        for song, windows in all_index.items():
            if song == query_song:
                continue
            for bar, emb in windows:
                sim = cosine_sim(query_emb, emb)
                candidates.append((song, bar, sim))
        candidates.sort(key=lambda x: -x[2])
        results.append((query_bar, candidates[:top_k]))
    return results


def plot_cross_song_heatmap(all_index, output_path, max_songs=12):
    """
    Heatmap of mean cosine similarity between all pairs of songs,
    using original-transform windows averaged per song.
    """
    songs = sorted(all_index.keys())[:max_songs]
    # mean embedding per song
    song_mean = {}
    for s in songs:
        vecs = np.stack([emb for _, emb in all_index[s]])
        song_mean[s] = vecs.mean(axis=0)

    n = len(songs)
    mat = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            mat[i, j] = cosine_sim(song_mean[songs[i]], song_mean[songs[j]])

    # short labels
    labels = [s.split("__", 1)[-1] for s in songs]

    fig, ax = plt.subplots(figsize=(max(8, n * 0.6), max(7, n * 0.55)))
    im = ax.imshow(mat, vmin=mat.min(), vmax=1.0, cmap="Blues")
    plt.colorbar(im, ax=ax, shrink=0.8, label="Mean Cosine Similarity")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_title("Cross-Song Mean Cosine Similarity\n(original windows, contrastive embeddings)",
                 fontsize=10, fontweight="bold")

    # annotate cells
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center",
                    fontsize=6, color="black" if mat[i, j] < 0.92 else "white")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", required=True)
    parser.add_argument("--output_dir",  required=True)
    parser.add_argument("--query_songs", nargs="+", default=None,
                        help="Base song IDs to use as queries (default: all Bach chorales found)")
    parser.add_argument("--top_k", type=int, default=5)
    args = parser.parse_args()

    out_dir = os.path.expanduser(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    print("Loading embeddings ...")
    embs, meta = load_results(args.results_dir)
    print(f"  {len(embs)} embeddings")

    index = build_index(embs, meta, transform="original")
    all_songs = sorted(index.keys())
    print(f"  {len(all_songs)} songs with original windows")

    # default: use bachchorales as queries (most musically structured)
    if args.query_songs:
        query_songs = [s for s in args.query_songs if s in index]
    else:
        query_songs = [s for s in all_songs if "bachchorales" in s]

    if not query_songs:
        query_songs = all_songs[:3]
    print(f"  Query songs: {query_songs}")

    report_path = os.path.join(out_dir, "nearest_neighbor_report.txt")
    with open(report_path, "w") as f:
        for qs in query_songs:
            ds = dataset_of(qs)
            header = f"\n{'='*65}\nQuery: {qs}  [{ds}]\n{'='*65}"
            print(header); f.write(header + "\n")

            results = nearest_neighbors(qs, index, index, top_k=args.top_k)
            for query_bar, neighbors in results:
                line = f"\n  bar {query_bar:03d}:"
                print(line); f.write(line + "\n")
                for rank, (n_song, n_bar, sim) in enumerate(neighbors, 1):
                    n_ds = dataset_of(n_song)
                    same_ds = "✓" if n_ds == ds else " "
                    row = f"    {rank}. {same_ds} {n_song}  bar {n_bar:03d}  sim={sim:.4f}  [{n_ds}]"
                    print(row); f.write(row + "\n")

    print(f"\nReport saved → {report_path}")

    print("\nPlotting cross-song similarity heatmap ...")
    plot_cross_song_heatmap(
        index,
        os.path.join(out_dir, "cross_song_similarity.png"))

    print("\nAll done.")


if __name__ == "__main__":
    main()
