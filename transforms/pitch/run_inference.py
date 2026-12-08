"""
run_inference.py

Runs inference on bar-snippet JSON files using a pretrained PatternGraph
encoder (epoch39), computes a mean-node embedding per snippet, then
visualizes with tSNE and UMAP.

Each snippet filename encodes its identity:
    {dataset}__{song_id}_original.json
    {dataset}__{song_id}_{transform}.json

Usage:
    python run_inference.py \
        --checkpoint ~/runs/graph_edge_pretrain/epoch39-step107839-val_loss2.7500.ckpt \
        --snippets_dir ~/transformations/snippets/2bar \
        --output_dir  ~/transformations/results/2bar
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()

import os
import sys
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Ellipse
import torch
from pathlib import Path
from sklearn.manifold import TSNE

sys.path.insert(0, _P.RAMODEL_DIR)
from ramodel.datasets.midi import MidiDataset, Piece
from ramodel.datasets.midi_graph import MidiGraphDataset
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch_geometric.data import Batch

try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

KNOWN_TRANSFORMS = ["pa_tt_simple", "pa_tt", "sp_pt", "retrograde", "invert", "ci", "di_simple", "di", "original", "pa"]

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
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "h", "p"]


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(checkpoint_path):
    print(f"Loading {checkpoint_path}")
    ckpt = torch.load(os.path.expanduser(checkpoint_path),
                      map_location="cpu", weights_only=False)
    cfg = OmegaConf.load(os.path.expanduser(
        _os.path.join(_P.PRETRAIN_HOME, "graph_edge_pretrain/config.yaml")))
    model = instantiate(cfg.model)
    missing, unexpected = model.load_state_dict(
        ckpt["state_dict"], strict=False)
    if missing:
        print(f"  missing keys: {len(missing)}")
    model.eval()
    print("  done.")
    return model


# ---------------------------------------------------------------------------
# Embedding extraction
# ---------------------------------------------------------------------------

def parse_filename(fname):
    """Return (song_id, transform) from e.g. 'bimmuda__BC001_sp_pt.json'.
    Window filenames like 'bimmuda__BC001__bar005.json' get transform='window'."""
    import re
    stem = fname.replace(".json", "")
    if re.search(r"__bar\d+$", stem):
        return stem, "window"
    for t in KNOWN_TRANSFORMS:
        if stem.endswith("_" + t):
            return stem[: -(len(t) + 1)], t
    return stem, "unknown"


def json_to_piece(path):
    with open(path) as f:
        song = json.load(f)
    return Piece.from_dict(song)


def get_embedding(model, piece):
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
        h = out["h"]           # [N_nodes, hidden_dim]
    return h.mean(dim=0).numpy()


def collect_all(model, snippets_dir):
    snippets_dir = os.path.expanduser(snippets_dir)
    files = sorted(f for f in os.listdir(snippets_dir) if f.endswith(".json"))
    print(f"Found {len(files)} snippet files in {snippets_dir}")

    embeddings, song_ids, transforms, datasets, filenames = [], [], [], [], []
    for fname in files:
        song_id, transform = parse_filename(fname)
        if transform == "unknown":
            print(f"  WARNING: skipping {fname} (unknown transform)")
            continue
        dataset = song_id.split("__")[0] if "__" in song_id else "unknown"
        try:
            piece = json_to_piece(os.path.join(snippets_dir, fname))
            emb = get_embedding(model, piece)
        except Exception as e:
            print(f"  ERROR {fname}: {e}")
            continue
        if emb is None:
            continue
        embeddings.append(emb)
        song_ids.append(song_id)
        transforms.append(transform)
        datasets.append(dataset)
        filenames.append(fname)

    print(f"Extracted {len(embeddings)} embeddings.")
    return np.array(embeddings), song_ids, transforms, datasets, filenames


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def draw_ellipses(ax, X_2d, song_ids):
    unique = set(song_ids)
    for s in unique:
        idx = [i for i, sid in enumerate(song_ids) if sid == s]
        if len(idx) < 3:
            continue
        pts = X_2d[idx]
        cov = np.cov(pts.T)
        vals, vecs = np.linalg.eigh(cov)
        order = vals.argsort()[::-1]
        vals, vecs = vals[order], vecs[:, order]
        angle = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
        w, h = 2 * 1.5 * np.sqrt(np.maximum(vals, 0))
        ell = Ellipse(xy=pts.mean(axis=0), width=w, height=h, angle=angle,
                      alpha=0.07, facecolor="gray", edgecolor="gray",
                      linewidth=0.6, zorder=1)
        ax.add_patch(ell)


def plot_embeddings(X_2d, song_ids, transforms, datasets, title, ax):
    unique_datasets = sorted(set(datasets))

    import matplotlib.cm as cm
    if not all(ds in DATASET_COLORS for ds in unique_datasets):
        cmap = cm.get_cmap("tab10", len(unique_datasets))
        ds_color = {ds: cmap(i) for i, ds in enumerate(unique_datasets)}
    else:
        ds_color = DATASET_COLORS

    for i, (x, y) in enumerate(X_2d):
        t = transforms[i]
        ds = datasets[i]
        color  = ds_color.get(ds, "#7f7f7f")
        marker = TRANSFORM_MARKERS.get(t, "o")
        ax.scatter(x, y, c=color, marker=marker, s=60, alpha=0.8,
                   edgecolors="white", linewidths=0.3, zorder=3)

    draw_ellipses(ax, X_2d, song_ids)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel("Component 1", fontsize=8)
    ax.set_ylabel("Component 2", fontsize=8)
    ax.tick_params(labelsize=7)

    return unique_datasets, ds_color


def save_figure(X_2d_tsne, X_2d_umap, song_ids, transforms, datasets, output_path, bar_len):
    has_umap = X_2d_umap is not None
    ncols = 2 if has_umap else 1
    fig, axes = plt.subplots(1, ncols, figsize=(10 * ncols, 9))
    if ncols == 1:
        axes = [axes]
    fig.subplots_adjust(bottom=0.22, wspace=0.3)

    unique_datasets, ds_color = plot_embeddings(
        X_2d_tsne, song_ids, transforms, datasets,
        f"tSNE — {bar_len}-bar snippets (epoch39)", axes[0])

    if has_umap:
        plot_embeddings(
            X_2d_umap, song_ids, transforms, datasets,
            f"UMAP — {bar_len}-bar snippets (epoch39)", axes[1])

    # legend: datasets (color)
    ds_handles = [
        mpatches.Patch(color=ds_color.get(ds, "#7f7f7f"), label=ds)
        for ds in unique_datasets
    ]
    fig.legend(handles=ds_handles, title="Dataset",
               loc="lower left", bbox_to_anchor=(0.01, 0.01),
               fontsize=8, title_fontsize=9, ncol=2, framealpha=0.9)

    # legend: transforms (marker shape)
    unique_transforms = sorted(set(transforms))
    t_handles = [
        plt.Line2D([0], [0], marker=TRANSFORM_MARKERS.get(t, "o"), color="gray",
                   linestyle="None", markersize=7, label=t)
        for t in unique_transforms
    ]
    fig.legend(handles=t_handles, title="Transformation",
               loc="lower right", bbox_to_anchor=(0.99, 0.01),
               fontsize=8, title_fontsize=9, ncol=2, framealpha=0.9)

    fig.suptitle(f"PatternGraph embeddings — {bar_len}-bar snippets",
                 fontsize=12, fontweight="bold")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved plot → {output_path}")
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def replot(output_dir, bar_len, perplexity_arg, no_umap):
    """Regenerate embeddings_plot.png from saved embeddings.npy + metadata.json."""
    embeddings = np.load(os.path.join(output_dir, "embeddings.npy"))
    with open(os.path.join(output_dir, "metadata.json")) as f:
        meta = json.load(f)
    song_ids  = [m["song_id"]  for m in meta]
    transforms = [m["transform"] for m in meta]
    datasets   = [m["dataset"]   for m in meta]

    perplexity = perplexity_arg or min(30, len(embeddings) // 3, len(embeddings) - 1)
    print(f"Running tSNE (perplexity={perplexity})...")
    X_tsne = TSNE(n_components=2, random_state=42,
                  perplexity=perplexity).fit_transform(embeddings)

    X_umap = None
    if HAS_UMAP and not no_umap:
        print("Running UMAP...")
        X_umap = umap.UMAP(n_components=2, random_state=42).fit_transform(embeddings)

    out_png = os.path.join(output_dir, "embeddings_plot.png")
    save_figure(X_tsne, X_umap, song_ids, transforms, datasets, out_png, bar_len)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",
                        default=_os.path.join(_P.PRETRAIN_HOME, "graph_edge_pretrain/epoch39-step107839-val_loss2.7500.ckpt"))
    parser.add_argument("--snippets_dir", default=None,
                        help="Required unless --replot is set")
    parser.add_argument("--output_dir",   required=True)
    parser.add_argument("--bar_len", type=int, default=None,
                        help="Informational label; inferred from snippets_dir if not set")
    parser.add_argument("--perplexity", type=float, default=None,
                        help="tSNE perplexity (default: auto)")
    parser.add_argument("--no_umap", action="store_true")
    parser.add_argument("--replot", action="store_true",
                        help="Skip inference; regenerate plot from saved embeddings.npy + metadata.json")
    args = parser.parse_args()

    output_dir = os.path.expanduser(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    bar_len = args.bar_len or (
        Path(os.path.expanduser(args.snippets_dir)).name if args.snippets_dir else
        Path(output_dir).name)

    if args.replot:
        print(f"Replotting from {output_dir}/embeddings.npy ...")
        replot(output_dir, bar_len, args.perplexity, args.no_umap)
        return

    if not args.snippets_dir:
        print("ERROR: --snippets_dir is required unless --replot is set")
        return

    model = load_model(args.checkpoint)
    embeddings, song_ids, transforms, datasets, filenames = collect_all(model, args.snippets_dir)

    if len(embeddings) < 4:
        print("Not enough embeddings to visualize.")
        return

    # save raw embeddings for later reuse
    np.save(os.path.join(output_dir, "embeddings.npy"), embeddings)
    meta = [{"song_id": s, "transform": t, "dataset": d, "filename": fn}
            for s, t, d, fn in zip(song_ids, transforms, datasets, filenames)]
    with open(os.path.join(output_dir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved embeddings + metadata → {output_dir}")

    # tSNE
    perplexity = args.perplexity or min(30, len(embeddings) // 3, len(embeddings) - 1)
    print(f"Running tSNE (perplexity={perplexity})...")
    X_tsne = TSNE(n_components=2, random_state=42,
                  perplexity=perplexity).fit_transform(embeddings)

    # UMAP (optional)
    X_umap = None
    if HAS_UMAP and not args.no_umap:
        print("Running UMAP...")
        X_umap = umap.UMAP(n_components=2, random_state=42).fit_transform(embeddings)
    elif not HAS_UMAP:
        print("UMAP not installed, skipping (pip install umap-learn to enable)")

    out_png = os.path.join(output_dir, "embeddings_plot.png")
    save_figure(X_tsne, X_umap, song_ids, transforms, datasets, out_png, bar_len)


if __name__ == "__main__":
    main()
