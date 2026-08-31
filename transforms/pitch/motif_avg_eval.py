# -*- coding: utf-8 -*-
"""
motif_avg_eval.py

Two analyses on pre-computed sliding-window embeddings (no GPU required):

1. Motif centroid analysis (#2)
   For each (song, bar-window) position, average embeddings across all
   transform variants → one transform-invariant centroid per musical passage.
   Then measure intra-song vs inter-song cosine similarity on those centroids,
   and compare against original-only windows (as in cosine_eval.py).

2. Transform distance geometry (#4)
   For each window, cosine distance from original to each transform.
   Shows which transforms are hardest (largest distance), and how that changes
   before vs. after contrastive fine-tuning.

3. Note distribution check (#1)
   tSNE of original-only windows colored by per-snippet note statistics
   (mean pitch, pitch range, note count, mean duration).
   If the tSNE shows clean color gradients, the model is encoding note
   statistics. If colors are scattered, it's encoding something more structural.

Usage:
    python motif_avg_eval.py \\
        --pretrain_dir    ~/transformations/results/4bar_slide \\
        --contrastive_dir ~/transformations/results/contrastive/4bar_slide \\
        --snippets_dir    ~/transformations/snippets/4bar_slide \\
        --output_dir      ~/transformations/results/motif_avg
"""

import os
import sys
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import defaultdict
from itertools import combinations
from sklearn.manifold import TSNE


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def cosine_sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


def load_results(results_dir):
    d = os.path.expanduser(results_dir)
    embs = np.load(os.path.join(d, "embeddings.npy"))
    with open(os.path.join(d, "metadata.json")) as f:
        meta = json.load(f)
    return embs, meta


def base_song(song_id):
    """'bachchorales__BC001__bar003' -> 'bachchorales__BC001'"""
    parts = song_id.rsplit("__bar", 1)
    if len(parts) == 2 and parts[1].isdigit():
        return parts[0]
    return song_id


def bar_index(song_id):
    parts = song_id.rsplit("__bar", 1)
    return int(parts[1]) if len(parts) == 2 and parts[1].isdigit() else -1


def dataset_of(song_id):
    return song_id.split("__")[0] if "__" in song_id else "unknown"


def fmt(values, label=None):
    if not values:
        return "n/a"
    arr = np.array(values)
    return f"{arr.mean():.4f} ± {arr.std():.4f}  (n={len(arr)})"


DATASET_COLORS = {
    "bachchorales": "#1f77b4",
    "barbershop":   "#ff7f0e",
    "bimmuda":      "#2ca02c",
    "cmad":         "#d62728",
    "melodyhub":    "#9467bd",
    "pop909cl":     "#8c564b",
    "urmp":         "#e377c2",
}
MARKERS_LIST = ["o", "s", "^", "D", "v", "P", "X", "*", "h", "p", "<", ">"]


# ---------------------------------------------------------------------------
# Analysis 1: Motif centroids
# ---------------------------------------------------------------------------

def compute_motif_centroids(embeddings, metadata):
    """Average embeddings across all transforms for each (base_song, bar_index)."""
    window_embs = defaultdict(list)
    for i, m in enumerate(metadata):
        key = (base_song(m["song_id"]), bar_index(m["song_id"]))
        window_embs[key].append(embeddings[i])
    return {k: np.mean(np.stack(v), axis=0) for k, v in window_embs.items()}


def centroid_intra_inter(centroids):
    """Intra-song / inter-song cosine sim on motif centroids."""
    song_bars = defaultdict(list)
    for (song, _), emb in centroids.items():
        song_bars[song].append(emb)

    intra = []
    for embs in song_bars.values():
        for a, b in combinations(embs, 2):
            intra.append(cosine_sim(a, b))

    songs = list(song_bars.keys())
    inter = []
    for i, j in combinations(range(len(songs)), 2):
        for ea in song_bars[songs[i]]:
            for eb in song_bars[songs[j]]:
                inter.append(cosine_sim(ea, eb))

    return intra, inter


def original_only_intra_inter(embeddings, metadata):
    """Intra/inter-song on original-transform windows only."""
    song_embs = defaultdict(list)
    for i, m in enumerate(metadata):
        if m["transform"] == "original":
            song_embs[base_song(m["song_id"])].append(embeddings[i])

    intra = []
    for embs in song_embs.values():
        for a, b in combinations(embs, 2):
            intra.append(cosine_sim(a, b))

    songs = list(song_embs.keys())
    inter = []
    for i, j in combinations(range(len(songs)), 2):
        for ea in song_embs[songs[i]]:
            for eb in song_embs[songs[j]]:
                inter.append(cosine_sim(ea, eb))

    return intra, inter


# ---------------------------------------------------------------------------
# Analysis 2: Transform distance geometry
# ---------------------------------------------------------------------------

def transform_distances(embeddings, metadata):
    """
    For each window, cosine distance from original to each transform.
    Returns {transform: [distance, ...]}
    """
    window_data = defaultdict(dict)
    for i, m in enumerate(metadata):
        key = (base_song(m["song_id"]), bar_index(m["song_id"]))
        window_data[key][m["transform"]] = embeddings[i]

    distances = defaultdict(list)
    for tmap in window_data.values():
        if "original" not in tmap:
            continue
        orig = tmap["original"]
        for t, emb in tmap.items():
            if t != "original":
                distances[t].append(1.0 - cosine_sim(orig, emb))
    return distances


# ---------------------------------------------------------------------------
# Analysis 3: Note statistics
# ---------------------------------------------------------------------------

def extract_note_stats(snippets_dir, song_id):
    """Extract pitch/rhythm statistics from original snippet JSON."""
    path = os.path.join(os.path.expanduser(snippets_dir),
                        f"{song_id}_original.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        d = json.load(f)
    all_notes = [n for m in d.get("measures", []) for n in m.get("notes", [])]
    melody_notes = [n for n in all_notes if n.get("is_melody", False)]
    if not melody_notes:
        # fallback: use the part with the highest mean pitch (top voice)
        from collections import defaultdict
        part_notes = defaultdict(list)
        for n in all_notes:
            part_notes[n.get("part", 0)].append(n)
        if not part_notes:
            return None
        top_part = max(part_notes, key=lambda p: np.mean([n["pitch"] for n in part_notes[p]]))
        melody_notes = part_notes[top_part]
    pitches = [n["pitch"] for n in melody_notes]
    durs    = [n["dur"]   for n in melody_notes]
    if not pitches:
        return None
    return {
        "mean_pitch":  np.mean(pitches),
        "pitch_range": float(max(pitches) - min(pitches)),
        "note_count":  float(len(pitches)),
        "mean_dur":    np.mean(durs),
    }


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_transform_distances(pre_dists, cont_dists, output_path):
    """Bar chart: per-transform mean cosine distance before vs after."""
    all_t = sorted(set(list(pre_dists.keys()) + list(cont_dists.keys())))
    pre_m  = [np.mean(pre_dists.get(t, [np.nan])) for t in all_t]
    pre_e  = [np.std(pre_dists.get(t, [0.0]))     for t in all_t]
    cont_m = [np.mean(cont_dists.get(t, [np.nan])) for t in all_t]
    cont_e = [np.std(cont_dists.get(t, [0.0]))     for t in all_t]

    x = np.arange(len(all_t))
    w = 0.38
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - w/2, pre_m,  w, yerr=pre_e,  label="Pretrained",
           color="#4C72B0", capsize=3, error_kw={"linewidth": 0.8})
    ax.bar(x + w/2, cont_m, w, yerr=cont_e, label="Contrastive",
           color="#DD8452", capsize=3, error_kw={"linewidth": 0.8})
    ax.set_xticks(x)
    ax.set_xticklabels(all_t, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Cosine Distance from Original", fontsize=10)
    ax.set_title("Transform Distance Geometry — Pretrained vs Contrastive",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(bottom=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {output_path}")


def plot_motif_centroid_tsne(pre_centroids, cont_centroids, output_path):
    """Side-by-side tSNE of motif centroids, colored by dataset, shaped by song."""
    keys_pre  = list(pre_centroids.keys())
    keys_cont = list(cont_centroids.keys())
    embs_pre  = np.stack([pre_centroids[k]  for k in keys_pre])
    embs_cont = np.stack([cont_centroids[k] for k in keys_cont])

    songs_pre  = [k[0] for k in keys_pre]
    songs_cont = [k[0] for k in keys_cont]
    unique_songs = sorted(set(songs_pre))
    song_to_marker = {s: MARKERS_LIST[i % len(MARKERS_LIST)]
                      for i, s in enumerate(unique_songs)}
    ds_set = sorted(set(dataset_of(s) for s in unique_songs))

    perp = min(15, len(embs_pre) - 1)
    combined_2d = TSNE(n_components=2, random_state=42, perplexity=perp).fit_transform(
        np.vstack([embs_pre, embs_cont]))
    pre_2d  = combined_2d[:len(embs_pre)]
    cont_2d = combined_2d[len(embs_pre):]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle("tSNE of Motif Centroids (avg across transforms)\n"
                 "Color = dataset · Marker = song",
                 fontsize=12, fontweight="bold")

    for ax, pts, songs, title in [
        (ax1, pre_2d,  songs_pre,  "Pretrained"),
        (ax2, cont_2d, songs_cont, "Contrastive"),
    ]:
        for i, (x, y) in enumerate(pts):
            s = songs[i]
            ax.scatter(x, y,
                       c=DATASET_COLORS.get(dataset_of(s), "#7f7f7f"),
                       marker=song_to_marker.get(s, "o"),
                       s=80, alpha=0.85, edgecolors="white", linewidths=0.3)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("tSNE-1", fontsize=9)
        ax.set_ylabel("tSNE-2", fontsize=9)
        ax.set_aspect("equal", "datalim")

    handles = [mpatches.Patch(color=DATASET_COLORS.get(ds, "#7f7f7f"), label=ds)
               for ds in ds_set]
    fig.legend(handles=handles, title="Dataset", loc="lower center",
               ncol=min(len(ds_set), 7), fontsize=8, bbox_to_anchor=(0.5, 0.01))
    plt.tight_layout(rect=[0, 0.07, 1, 1])
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {output_path}")


def plot_note_stats_tsne(embeddings, metadata, snippets_dir, output_path):
    """
    tSNE of original-only embeddings colored by per-snippet note statistics.
    If you see clean color gradients, the model is capturing note distribution.
    If colors are scattered, it's capturing melodic/rhythmic structure instead.
    """
    orig_embs, stats_list, song_labels = [], [], []
    for i, m in enumerate(metadata):
        if m["transform"] != "original":
            continue
        stats = extract_note_stats(snippets_dir, m["song_id"])
        if stats is None:
            continue
        orig_embs.append(embeddings[i])
        stats_list.append(stats)
        song_labels.append(base_song(m["song_id"]))

    if len(orig_embs) < 5:
        print("  Not enough original windows for note stats tSNE, skipping.")
        return

    emb_arr = np.stack(orig_embs)
    perp = min(15, len(emb_arr) - 1)
    X_2d = TSNE(n_components=2, random_state=42, perplexity=perp).fit_transform(emb_arr)

    stat_keys   = ["mean_pitch", "pitch_range", "note_count", "mean_dur"]
    stat_labels = ["Mean Pitch", "Pitch Range", "Note Count", "Mean Duration"]

    fig, axes = plt.subplots(1, 4, figsize=(22, 5))
    fig.suptitle(
        "tSNE of Original Windows — Colored by Note Statistics\n"
        "Clean gradients = model encodes note distribution  ·  "
        "Scattered = model encodes structure",
        fontsize=10, fontweight="bold")

    for ax, key, label in zip(axes, stat_keys, stat_labels):
        vals = np.array([s[key] for s in stats_list], dtype=float)
        sc = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=vals, cmap="viridis",
                        s=60, alpha=0.85, edgecolors="white", linewidths=0.3)
        plt.colorbar(sc, ax=ax, shrink=0.8)
        ax.set_title(label, fontsize=10, fontweight="bold")
        ax.set_xlabel("tSNE-1", fontsize=8)
        ax.set_ylabel("tSNE-2", fontsize=8)
        ax.set_aspect("equal", "datalim")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {output_path}")


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def print_and_write(lines, f):
    for line in lines:
        print(line)
        f.write(line + "\n")


def run_report(pre_embs, pre_meta, cont_embs, cont_meta, out_dir):
    report_path = os.path.join(out_dir, "motif_avg_report.txt")
    with open(report_path, "w") as f:
        lines = ["=" * 65, "Motif Centroid Analysis (#2)", "=" * 65, ""]
        print_and_write(lines, f)

        pre_c  = compute_motif_centroids(pre_embs, pre_meta)
        cont_c = compute_motif_centroids(cont_embs, cont_meta)

        pre_c_intra,  pre_c_inter  = centroid_intra_inter(pre_c)
        cont_c_intra, cont_c_inter = centroid_intra_inter(cont_c)
        pre_o_intra,  pre_o_inter  = original_only_intra_inter(pre_embs, pre_meta)
        cont_o_intra, cont_o_inter = original_only_intra_inter(cont_embs, cont_meta)

        def gap(intra, inter):
            if intra and inter:
                return f"{np.mean(intra) - np.mean(inter):.4f}"
            return "n/a"

        lines = [
            "--- Pretrained ---",
            f"  original-only  intra: {fmt(pre_o_intra)}",
            f"  original-only  inter: {fmt(pre_o_inter)}",
            f"  original-only  gap:   {gap(pre_o_intra, pre_o_inter)}",
            f"  motif centroid intra: {fmt(pre_c_intra)}",
            f"  motif centroid inter: {fmt(pre_c_inter)}",
            f"  motif centroid gap:   {gap(pre_c_intra, pre_c_inter)}",
            "",
            "--- Contrastive ---",
            f"  original-only  intra: {fmt(cont_o_intra)}",
            f"  original-only  inter: {fmt(cont_o_inter)}",
            f"  original-only  gap:   {gap(cont_o_intra, cont_o_inter)}",
            f"  motif centroid intra: {fmt(cont_c_intra)}",
            f"  motif centroid inter: {fmt(cont_c_inter)}",
            f"  motif centroid gap:   {gap(cont_c_intra, cont_c_inter)}",
            "",
            "=" * 65,
            "Transform Distance Geometry (#4)",
            "=" * 65,
        ]
        print_and_write(lines, f)

        pre_dists  = transform_distances(pre_embs, pre_meta)
        cont_dists = transform_distances(cont_embs, cont_meta)
        all_t = sorted(set(list(pre_dists.keys()) + list(cont_dists.keys())))

        header = f"  {'Transform':<20} {'Pretrained dist':>18} {'Contrastive dist':>18}"
        print_and_write([header, "-" * 60], f)
        for t in all_t:
            pd = np.mean(pre_dists.get(t, [np.nan]))
            cd = np.mean(cont_dists.get(t, [np.nan]))
            row = f"  {t:<20} {pd:>18.4f} {cd:>18.4f}"
            print_and_write([row], f)

        # --- per-dataset intra / inter ---
        lines = ["", "=" * 65, "Per-Dataset Intra-Song Similarity (original-only)", "=" * 65]
        print_and_write(lines, f)

        header = f"  {'Dataset':<20} {'Pre intra':>12} {'Pre inter':>12} {'Pre gap':>10}  " \
                 f"{'Cont intra':>12} {'Cont inter':>12} {'Cont gap':>10}"
        print_and_write([header, "-" * 95], f)

        def _ds_orig_intra_inter(embs, meta, ds_name):
            song_embs = defaultdict(list)
            for i, m in enumerate(meta):
                if m["transform"] == "original" and dataset_of(m["song_id"]) == ds_name:
                    song_embs[base_song(m["song_id"])].append(embs[i])
            intra, inter = [], []
            for emb_list in song_embs.values():
                for a, b in combinations(emb_list, 2):
                    intra.append(cosine_sim(a, b))
            songs = list(song_embs.keys())
            for i, j in combinations(range(len(songs)), 2):
                for ea in song_embs[songs[i]]:
                    for eb in song_embs[songs[j]]:
                        inter.append(cosine_sim(ea, eb))
            return intra, inter

        datasets = sorted(set(dataset_of(m["song_id"]) for m in pre_meta))
        for ds in datasets:
            pi, px = _ds_orig_intra_inter(pre_embs, pre_meta, ds)
            ci_, cx = _ds_orig_intra_inter(cont_embs, cont_meta, ds)
            pi_m = np.mean(pi) if pi else float("nan")
            px_m = np.mean(px) if px else float("nan")
            ci_m = np.mean(ci_) if ci_ else float("nan")
            cx_m = np.mean(cx) if cx else float("nan")
            row = (f"  {ds:<20} {pi_m:>12.4f} {px_m:>12.4f} {pi_m - px_m:>10.4f}  "
                   f"{ci_m:>12.4f} {cx_m:>12.4f} {ci_m - cx_m:>10.4f}")
            print_and_write([row], f)

        # --- cross-dataset similarity matrix (contrastive, original-only) ---
        lines = ["", "=" * 65, "Cross-Dataset Similarity Matrix (contrastive, original-only)", "=" * 65]
        print_and_write(lines, f)

        ds_embs = defaultdict(list)
        for i, m in enumerate(cont_meta):
            if m["transform"] == "original":
                ds_embs[dataset_of(m["song_id"])].append(cont_embs[i])
        ds_centroids = {ds: np.mean(np.stack(v), axis=0) for ds, v in ds_embs.items()}
        ds_list = sorted(ds_centroids.keys())

        header = "  " + f"{'':>16}" + "".join(f"{d:>14}" for d in ds_list)
        print_and_write([header], f)
        for da in ds_list:
            row = f"  {da:>16}"
            for db in ds_list:
                sim = cosine_sim(ds_centroids[da], ds_centroids[db])
                row += f"{sim:>14.4f}"
            print_and_write([row], f)

        # --- transform distances with % reduction ---
        lines = ["", "=" * 65, "Transform Distance Reduction Summary", "=" * 65]
        print_and_write(lines, f)
        header2 = f"  {'Transform':<20} {'Pre dist':>10} {'Cont dist':>10} {'Reduction':>12}"
        print_and_write([header2, "-" * 58], f)
        for t in all_t:
            pd_ = np.mean(pre_dists.get(t, [np.nan]))
            cd_ = np.mean(cont_dists.get(t, [np.nan]))
            pct = (1 - cd_ / pd_) * 100 if pd_ > 0 else float("nan")
            row = f"  {t:<20} {pd_:>10.4f} {cd_:>10.4f} {pct:>11.1f}%"
            print_and_write([row], f)

        print_and_write([""], f)

    print(f"\nReport saved → {report_path}")
    return pre_c, cont_c, pre_dists, cont_dists


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrain_dir",    required=True,
                        help="Dir with pretrained embeddings.npy + metadata.json")
    parser.add_argument("--contrastive_dir", required=True,
                        help="Dir with contrastive embeddings.npy + metadata.json")
    parser.add_argument("--snippets_dir",    required=True,
                        help="Dir with original snippet JSONs (for note stats)")
    parser.add_argument("--output_dir",      required=True)
    parser.add_argument("--dataset",         default=None,
                        help="Filter to a single dataset (e.g. bachchorales, pop909cl, urmp)")
    args = parser.parse_args()

    out_dir = os.path.expanduser(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    print("Loading pretrained embeddings ...")
    pre_embs, pre_meta = load_results(args.pretrain_dir)
    print(f"  {len(pre_embs)} embeddings")

    print("Loading contrastive embeddings ...")
    cont_embs, cont_meta = load_results(args.contrastive_dir)
    print(f"  {len(cont_embs)} embeddings")

    if args.dataset:
        def _filter(embs, meta, ds):
            idxs = [i for i, m in enumerate(meta) if dataset_of(m["song_id"]) == ds]
            if not idxs:
                raise ValueError(f"No entries found for dataset '{ds}'")
            print(f"  Filtered to dataset '{ds}': {len(idxs)} / {len(meta)} entries")
            return embs[np.array(idxs)], [meta[i] for i in idxs]
        pre_embs,  pre_meta  = _filter(pre_embs,  pre_meta,  args.dataset)
        cont_embs, cont_meta = _filter(cont_embs, cont_meta, args.dataset)

    pre_c, cont_c, pre_dists, cont_dists = run_report(
        pre_embs, pre_meta, cont_embs, cont_meta, out_dir)

    print("\nPlotting transform distances ...")
    plot_transform_distances(
        pre_dists, cont_dists,
        os.path.join(out_dir, "transform_distances.png"))

    print("\nPlotting motif centroid tSNE ...")
    plot_motif_centroid_tsne(
        pre_c, cont_c,
        os.path.join(out_dir, "motif_centroid_tsne.png"))

    print("\nPlotting note stats tSNE (contrastive) ...")
    plot_note_stats_tsne(
        cont_embs, cont_meta,
        args.snippets_dir,
        os.path.join(out_dir, "note_stats_tsne.png"))

    print("\nAll done.")


if __name__ == "__main__":
    main()
