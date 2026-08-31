"""
cosine_eval.py

Computes cosine similarity metrics on sliding-window embeddings:

  1. Intra-song (original)     — avg cosine sim between original windows from the same song
  2. Transformation preservation — avg cosine sim between each original window and its
                                   transformed counterpart (per transform type)
  3. Inter-song                 — avg cosine sim between original windows from different songs

Outputs a per-dataset table and an overall summary.

Usage:
    python cosine_eval.py \
        --results_dir ~/transformations/results/4bar_slide \
        --output      ~/transformations/results/4bar_slide/cosine_eval.txt
"""

import os
import json
import argparse
import numpy as np
from collections import defaultdict
from itertools import combinations


def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)


def base_song_id(song_id):
    """Strip __barNNN suffix to get the base song identity."""
    parts = song_id.rsplit("__bar", 1)
    return parts[0] if len(parts) == 2 and parts[1].isdigit() else song_id


def dataset_of(song_id):
    return song_id.split("__")[0] if "__" in song_id else "unknown"


def load(results_dir):
    embeddings = np.load(os.path.join(results_dir, "embeddings.npy"))
    with open(os.path.join(results_dir, "metadata.json")) as f:
        metadata = json.load(f)
    return embeddings, metadata


def compute_metrics(embeddings, metadata):
    # Index: base_song → transform → list of embedding indices
    song_transform = defaultdict(lambda: defaultdict(list))
    for i, m in enumerate(metadata):
        base = base_song_id(m["song_id"])
        song_transform[base][m["transform"]].append(i)

    datasets = sorted({dataset_of(s) for s in song_transform})
    results = {}

    for ds in datasets:
        songs = [s for s in song_transform if dataset_of(s) == ds]
        if not songs:
            continue

        # --- intra-song similarity (original windows within same song) ---
        intra_sims = []
        for song in songs:
            orig_idx = song_transform[song].get("original", [])
            if len(orig_idx) < 2:
                continue
            vecs = embeddings[orig_idx]
            for i, j in combinations(range(len(vecs)), 2):
                intra_sims.append(cosine_sim(vecs[i], vecs[j]))

        # --- inter-song similarity (original windows across different songs) ---
        inter_sims = []
        song_orig_vecs = {}
        for song in songs:
            orig_idx = song_transform[song].get("original", [])
            if orig_idx:
                song_orig_vecs[song] = embeddings[orig_idx]
        for s1, s2 in combinations(song_orig_vecs.keys(), 2):
            for v1 in song_orig_vecs[s1]:
                for v2 in song_orig_vecs[s2]:
                    inter_sims.append(cosine_sim(v1, v2))

        # --- transformation preservation (per transform) ---
        all_transforms = sorted({t for song in songs
                                  for t in song_transform[song] if t != "original"})
        transform_sims = {}
        for t in all_transforms:
            sims = []
            for song in songs:
                orig_idx = song_transform[song].get("original", [])
                trans_idx = song_transform[song].get(t, [])
                # pair by position (window index order preserved)
                for oi, ti in zip(orig_idx, trans_idx):
                    sims.append(cosine_sim(embeddings[oi], embeddings[ti]))
            transform_sims[t] = sims

        results[ds] = {
            "songs": len(songs),
            "intra": intra_sims,
            "inter": inter_sims,
            "transforms": transform_sims,
        }

    return results


def fmt(values, label=None):
    if not values:
        return "  n/a"
    arr = np.array(values)
    s = f"  {arr.mean():.4f} ± {arr.std():.4f}  (n={len(arr)})"
    return s


def report(results, output_path=None):
    lines = []
    lines.append("=" * 70)
    lines.append("Cosine Similarity Evaluation")
    lines.append("=" * 70)

    all_intra, all_inter = [], []
    all_transform_sims = defaultdict(list)

    for ds, r in sorted(results.items()):
        lines.append(f"\n--- {ds} ({r['songs']} songs) ---")
        lines.append(f"  Intra-song (original windows):  {fmt(r['intra'])}")
        lines.append(f"  Inter-song (original windows):  {fmt(r['inter'])}")
        lines.append(f"  Transformation preservation:")
        for t, sims in sorted(r["transforms"].items()):
            lines.append(f"    {t:20s}: {fmt(sims)}")
            all_transform_sims[t].extend(sims)
        all_intra.extend(r["intra"])
        all_inter.extend(r["inter"])

    lines.append("\n" + "=" * 70)
    lines.append("OVERALL SUMMARY")
    lines.append("=" * 70)
    lines.append(f"  Intra-song (original):  {fmt(all_intra)}")
    lines.append(f"  Inter-song (original):  {fmt(all_inter)}")
    lines.append(f"  Transformation preservation:")
    for t, sims in sorted(all_transform_sims.items()):
        lines.append(f"    {t:20s}: {fmt(sims)}")

    gap = np.mean(all_intra) - np.mean(all_inter) if all_intra and all_inter else float("nan")
    lines.append(f"\n  Intra - Inter gap:  {gap:.4f}  (higher = better song separation)")

    text = "\n".join(lines)
    print(text)
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w") as f:
            f.write(text + "\n")
        print(f"\nSaved → {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", required=True)
    parser.add_argument("--output", default=None,
                        help="Path to save text report (default: results_dir/cosine_eval.txt)")
    args = parser.parse_args()

    results_dir = os.path.expanduser(args.results_dir)
    output = os.path.expanduser(args.output) if args.output else \
             os.path.join(results_dir, "cosine_eval.txt")

    print(f"Loading embeddings from {results_dir} ...")
    embeddings, metadata = load(results_dir)
    print(f"  {len(embeddings)} embeddings loaded.")

    results = compute_metrics(embeddings, metadata)
    report(results, output)


if __name__ == "__main__":
    main()
