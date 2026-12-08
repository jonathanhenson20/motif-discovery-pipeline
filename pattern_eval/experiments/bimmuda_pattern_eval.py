"""
bimmuda_pattern_eval.py

Pattern discovery on BiMMuDa "full" melody files.
Runs 4-bar sliding window inference and looks for recurring melodic patterns
by clustering windows with high cosine similarity.

Supports side-by-side comparison of pretrain vs contrastive encoder.

Usage:
    python bimmuda_pattern_eval.py \\
        --jsonl /scratch/jhenson3/datasets/processed_jsonl_files/bimmuda_processed.jsonl \\
        --songs 1950_01 1950_03 1951_04 \\
        --checkpoint ~/runs/graph_edge_pretrain/epoch39-step107839-val_loss2.7500.ckpt \\
                     ~/runs/contrastive_melody/encoder_contrastive.ckpt \\
        --labels pretrain contrastive \\
        --bar_len 4 \\
        --threshold 0.93 \\
        --output_dir ~/transformations/results/bimmuda_pattern_eval

    # pick songs by index (0-based) instead of name prefix:
    python bimmuda_pattern_eval.py \\
        --jsonl ... --song_indices 0 2 4 --checkpoint ...
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()

import os
import sys
import re
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

import torch

sys.path.insert(0, _P.RAMODEL_DIR)
from ramodel.datasets.midi import MidiDataset, Piece
from ramodel.datasets.midi_graph import MidiGraphDataset
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch_geometric.data import Batch


JSONL_DEFAULT = _os.path.join(_P.DATA_ROOT, "processed_jsonl_files/bimmuda_processed.jsonl")


# ---------------------------------------------------------------------------
# Model loading (same approach as urpattern_eval.py)
# ---------------------------------------------------------------------------

def load_model(checkpoint_path):
    print(f"  Loading {checkpoint_path}")
    ckpt = torch.load(os.path.expanduser(checkpoint_path),
                      map_location="cpu", weights_only=False)
    cfg = OmegaConf.load(_os.path.join(_P.PRETRAIN_HOME, "graph_edge_pretrain/config.yaml"))
    model = instantiate(cfg.model)
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    if missing:
        print(f"    missing keys: {len(missing)}")
    model.eval()
    return model


def get_embedding(model, piece_dict):
    """Embed a single snippet dict → 1D numpy vector (mean over nodes)."""
    piece = Piece.from_dict(piece_dict)

    class _Single:
        pieces = None
        items = [(0, 0)]
        def __len__(self): return 1
        def __getitem__(self, _):
            return MidiDataset.collect_notes(
                MidiDataset, self.pieces[0].measures, self.pieces[0].name)

    ds = _Single()
    ds.pieces = [piece]
    graph_ds = MidiGraphDataset(base_dataset=ds,
                                p_mask_pitch=0.0, p_mask_dur=0.0, p_mask_pos=0.0)
    if len(graph_ds) == 0:
        return None
    batch = Batch.from_data_list([graph_ds[0]])
    with torch.no_grad():
        out = model._shared_step(batch, infer=True)
        h = out["h"]
    return h.mean(dim=0).numpy()


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def song_id_from_name(name):
    """Extract short song id from path like '.../1950_01_full.mid' → '1950_01'."""
    stem = os.path.basename(name).replace("_full.mid", "")
    return stem


def load_full_songs(jsonl_path):
    """Return list of (song_id, piece_dict) for all _full.mid entries."""
    songs = []
    with open(jsonl_path) as f:
        for line in f:
            d = json.loads(line)
            if d["name"].endswith("_full.mid"):
                sid = song_id_from_name(d["name"])
                songs.append((sid, d))
    return songs


def make_windows(piece_dict, bar_len=1, step=None):
    """Windows of bar_len measures, step defaults to bar_len (non-overlapping).
    Returns list of (measure_num, snippet_dict) using the score's measure numbers."""
    measures = piece_dict["measures"]
    n = len(measures)
    s = step if step is not None else bar_len
    windows = []
    for i in range(0, n - bar_len + 1, s):
        window_measures = measures[i: i + bar_len]
        if not any(m["notes"] for m in window_measures):
            continue
        measure_num = window_measures[0].get("num", i + 1)
        snippet = {
            "name": piece_dict["name"],
            "metadata": {"bar_len": bar_len, "window_index": i},
            "measures": window_measures,
        }
        windows.append((measure_num, snippet))
    return windows


# ---------------------------------------------------------------------------
# Similarity & clustering
# ---------------------------------------------------------------------------

def cosine_sim_matrix(embeddings):
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-10
    normed = embeddings / norms
    return normed @ normed.T


def cluster_windows(sim_matrix, threshold):
    dist = np.clip(1.0 - sim_matrix, 0, None)
    np.fill_diagonal(dist, 0)
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="average")
    labels = fcluster(Z, t=1.0 - threshold, criterion="distance")
    return labels


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_report(song_id, label, window_bars, cluster_labels, sim_matrix):
    n = len(window_bars)
    print(f"\n{'='*60}")
    print(f"  {song_id}  [{label}]  ({n} windows)")
    print(f"{'='*60}")

    # Summary stats
    off_diag = [(sim_matrix[i, j], abs(i - j))
                for i in range(n) for j in range(i + 1, n)]
    if off_diag:
        sims = [s for s, _ in off_diag]
        print(f"  Similarity: min={min(sims):.4f}  mean={np.mean(sims):.4f}  max={max(sims):.4f}")

    # Pattern groups: windows in the same cluster that are at least 4 bars apart
    groups = defaultdict(list)
    for bar, cl in zip(window_bars, cluster_labels):
        groups[cl].append(bar)
    recurring = {cl: bars for cl, bars in groups.items()
                 if len(bars) >= 2 and (max(bars) - min(bars)) >= 4}
    if recurring:
        print(f"\n  Recurring pattern groups (threshold={label}):")
        for cl, bars in sorted(recurring.items()):
            print(f"    Cluster {cl}: bars {bars}")
    else:
        print("\n  No recurring patterns found at this threshold.")

    # Per-window cluster table
    print(f"\n  {'Bar':>5}  {'Cluster':>8}")
    print(f"  {'-'*5}  {'-'*8}")
    for bar, cl in zip(window_bars, cluster_labels):
        print(f"  {bar:>5}  {cl:>8}")


CLUSTER_COLORS = [
    "#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00",
    "#a65628", "#f781bf", "#999999", "#66c2a5", "#fc8d62",
    "#8da0cb", "#e78ac3", "#a6d854", "#ffd92f", "#e5c494",
]

def plot_comparison(sim_matrices, all_cluster_labels, labels, window_bars, song_id, bar_len, output_path):
    n_models = len(sim_matrices)
    n = len(window_bars)
    vmin = min(max(0.7, s.min()) for s in sim_matrices)
    fs = max(4, 8 - n // 20)

    # Each model gets: [color strip | heatmap], separated by a gap
    ncols = n_models * 2
    width_ratios = []
    for _ in range(n_models):
        width_ratios += [0.08, 1.0]

    fig_w = max(8, n * 0.18) * n_models
    fig_h = max(5, n * 0.18)
    fig, axes = plt.subplots(1, ncols,
                             figsize=(fig_w, fig_h),
                             gridspec_kw={"width_ratios": width_ratios, "wspace": 0.05})

    tick_labels = [f"m{b}" for b in window_bars]

    for k, (sim, cluster_labels, lbl) in enumerate(zip(sim_matrices, all_cluster_labels, labels)):
        ax_strip = axes[k * 2]
        ax_heat  = axes[k * 2 + 1]

        unique_clusters = sorted(set(cluster_labels))
        color_map = {cl: CLUSTER_COLORS[i % len(CLUSTER_COLORS)]
                     for i, cl in enumerate(unique_clusters)}

        # Color strip showing cluster per row
        strip = np.array([[i] for i in range(n)])
        strip_colors = np.array([[list(plt.matplotlib.colors.to_rgb(color_map[cl]))]
                                  for cl in cluster_labels])
        ax_strip.imshow(strip_colors, aspect="auto", interpolation="nearest")
        ax_strip.set_xticks([])
        ax_strip.set_yticks(range(n))
        ax_strip.set_yticklabels(tick_labels, fontsize=fs)
        ax_strip.yaxis.set_tick_params(length=0)

        # Heatmap
        im = ax_heat.imshow(sim, vmin=vmin, vmax=1.0, cmap="YlOrRd", aspect="auto")
        plt.colorbar(im, ax=ax_heat, shrink=0.7, label="Cosine Similarity")
        ax_heat.set_xticks(range(n))
        ax_heat.set_xticklabels(tick_labels, rotation=90, fontsize=fs)
        ax_heat.set_yticks([])
        ax_heat.set_title(f"{lbl}  ({len(unique_clusters)} clusters)", fontsize=11)

    fig.suptitle(f"BiMMuDa: {song_id}  ({bar_len}-bar windows, non-overlapping)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"  Saved → {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl", default=JSONL_DEFAULT)
    parser.add_argument("--songs", nargs="+",
                        help="Song ID prefixes to select, e.g. 1950_01 1951_04")
    parser.add_argument("--song_indices", nargs="+", type=int,
                        help="0-based indices into the full-file list")
    parser.add_argument("--n_songs", type=int, default=3,
                        help="If neither --songs nor --song_indices, pick first N songs")
    parser.add_argument("--checkpoint", nargs="+", required=True)
    parser.add_argument("--labels", nargs="+")
    parser.add_argument("--bar_len", type=int, default=4)
    parser.add_argument("--step", type=int, default=None,
                        help="Window step in bars (default: bar_len = non-overlapping)")
    parser.add_argument("--threshold", type=float, default=0.93)
    parser.add_argument("--output_dir",
                        default=_os.path.join(_P.LEGACY_TRANSFORMATIONS, "results/bimmuda_pattern_eval"))
    args = parser.parse_args()

    output_dir = os.path.expanduser(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    if args.labels is None:
        defaults = ["pretrain", "contrastive", "model3", "model4"]
        args.labels = defaults[:len(args.checkpoint)]
    assert len(args.labels) == len(args.checkpoint), "Need one label per checkpoint"

    # Load songs
    print(f"Loading BiMMuDa full songs from {args.jsonl}")
    all_songs = load_full_songs(args.jsonl)
    print(f"  Found {len(all_songs)} full-melody songs")

    if args.songs:
        selected = [(sid, d) for sid, d in all_songs
                    if any(sid.startswith(p) for p in args.songs)]
    elif args.song_indices:
        selected = [all_songs[i] for i in args.song_indices if i < len(all_songs)]
    else:
        selected = all_songs[:args.n_songs]

    print(f"  Selected {len(selected)} songs: {[s for s, _ in selected]}")

    # Pre-load models
    models = {}
    for ckpt_path, label in zip(args.checkpoint, args.labels):
        models[label] = load_model(ckpt_path)

    report_path = os.path.join(output_dir, "report.txt")
    with open(report_path, "w") as report_f:
        report_f.write(f"BiMMuDa Pattern Discovery Report\n")
        report_f.write(f"bar_len={args.bar_len}  threshold={args.threshold}\n\n")

        for song_id, piece_dict in selected:
            n_measures = len(piece_dict["measures"])
            n_notes = sum(len(m["notes"]) for m in piece_dict["measures"])
            print(f"\n--- {song_id}: {n_measures} measures, {n_notes} notes ---")
            report_f.write(f"\n[{song_id}]  {n_measures} measures, {n_notes} notes\n")

            windows = make_windows(piece_dict, bar_len=args.bar_len, step=args.step)
            window_bars = [b for b, _ in windows]
            window_snippets = [s for _, s in windows]
            print(f"  {args.bar_len}-bar windows: {len(windows)}")

            if len(windows) < 2:
                print("  Too few windows, skipping.")
                continue

            all_sims = []
            all_clusters = []

            for label in args.labels:
                model = models[label]
                embeddings = []
                for snippet in window_snippets:
                    emb = get_embedding(model, snippet)
                    embeddings.append(emb if emb is not None else np.zeros(256))
                embeddings = np.array(embeddings)

                sim = cosine_sim_matrix(embeddings)
                clusters = cluster_windows(sim, args.threshold)
                all_sims.append(sim)
                all_clusters.append(clusters)

                print_report(song_id, label, window_bars, clusters, sim)

                # Write to report
                report_f.write(f"  [{label}]\n")
                groups = defaultdict(list)
                for bar, cl in zip(window_bars, clusters):
                    groups[cl].append(bar)
                recurring = {cl: bars for cl, bars in groups.items()
                             if len(bars) >= 2 and (max(bars) - min(bars)) >= 4}
                if recurring:
                    for cl, bars in sorted(recurring.items()):
                        report_f.write(f"    Cluster {cl}: bars {bars}\n")
                else:
                    report_f.write("    No recurring patterns\n")

            # Heatmap
            heatmap_path = os.path.join(output_dir, f"{song_id}_{args.bar_len}bar.png")
            plot_comparison(all_sims, all_clusters, args.labels, window_bars, song_id, args.bar_len, heatmap_path)

    print(f"\nReport written → {report_path}")


if __name__ == "__main__":
    main()
