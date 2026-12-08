#!/usr/bin/env python3
"""
urpattern_per_voice_histogram.py

Same intra/inter/null idea as urpattern_intra_inter_histogram.py, but pools
each window's embedding PER PART (see U.get_embeddings_by_part) instead of
blending every simultaneous voice into one vector. Confirmed motivation:
Bach-Invention1 shows ~zero intra/inter separation on every checkpoint
tested, and the whole-window pooling in get_embedding is documented to mix
all parts together -- on a 2-voice invention built from constant imitation
between comparably-weighted independent voices, that blending contaminates
a motif's embedding with whatever the OTHER voice happens to be doing at
each occurrence, which differs every time.

Reports BOTH the blended (whole-window) and per-voice numbers side by side
so the fix's actual effect is directly visible, not just asserted.

Usage:
    python urpattern_per_voice_histogram.py --piece Bach-Invention1 \
        --ckpt ~/contrastive/runs/40songs_1bar_v14/backbone_finetuned.ckpt
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import os
import sys
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import urpattern_eval as U


def build_per_voice_instances(model, piece_dict, window_snippets, part_motifs):
    """One instance per (window, part) where that part has an annotated
    label in that window. Returns (embeddings [n, D], label_sets [set, ...])."""
    embeddings, label_sets = [], []
    for snippet, motifs_by_part in zip(window_snippets, part_motifs):
        if not motifs_by_part:
            continue
        by_part = U.get_embeddings_by_part(model, snippet)
        for part_id, labels in motifs_by_part.items():
            if part_id in by_part:
                embeddings.append(by_part[part_id])
                label_sets.append(labels)
    return np.array(embeddings), label_sets


def pairwise_intra_inter(embeddings, label_sets, center=True):
    if len(embeddings) < 2:
        return [], []
    if center:
        embeddings = embeddings - embeddings.mean(axis=0)
    sim = U.cosine_sim_matrix(embeddings)
    intra, inter = [], []
    n = len(embeddings)
    for i in range(n):
        for j in range(i + 1, n):
            if label_sets[i] & label_sets[j]:
                intra.append(sim[i, j])
            else:
                inter.append(sim[i, j])
    return intra, inter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--piece", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ckpt-label", default=None)
    ap.add_argument("--beat_len", type=float, default=1.0)
    ap.add_argument("--out-dir", default=_os.path.join(_P.HOME_ANALYSIS_OUT, "pattern_recognition/urpattern_per_voice_histogram"))
    args = ap.parse_args()
    ckpt_label = args.ckpt_label or os.path.basename(os.path.dirname(os.path.abspath(args.ckpt)))

    os.makedirs(args.out_dir, exist_ok=True)

    piece_dict = U.load_piece(args.piece)
    piece_dict = U.drop_pickup_measure(piece_dict)
    note_to_motif = U.load_annotations(args.piece)

    windows = U.make_beat_windows(piece_dict, beat_len=args.beat_len)
    window_snippets = [s for _, s in windows]
    part_motifs = [U.dominant_motifs_per_part(s, note_to_motif) for s in window_snippets]

    model = U.load_model(args.ckpt)

    print(f"  [{ckpt_label}] {len(window_snippets)} windows", flush=True)

    # blended baseline -- whole-window pooling, matches
    # urpattern_intra_inter_histogram.py exactly
    blended_embs = np.array([U.get_embedding(model, s) for s in window_snippets])
    _, blended_intra, blended_inter, _ = U.evaluate_with_null(blended_embs, part_motifs, center=True)
    blended_intra_mean = float(np.mean(blended_intra)) if blended_intra else float("nan")
    blended_inter_mean = float(np.mean(blended_inter)) if blended_inter else float("nan")
    print(f"  [blended]   intra={blended_intra_mean:.4f} (n={len(blended_intra)})  "
          f"inter={blended_inter_mean:.4f} (n={len(blended_inter)})  "
          f"gap={blended_intra_mean - blended_inter_mean:.4f}", flush=True)

    # per-voice -- one instance per (window, labeled part), embedding pooled
    # from only that part's own nodes
    pv_embs, pv_labels = build_per_voice_instances(model, piece_dict, window_snippets, part_motifs)
    pv_intra, pv_inter = pairwise_intra_inter(pv_embs, pv_labels, center=True)
    pv_intra_mean = float(np.mean(pv_intra)) if pv_intra else float("nan")
    pv_inter_mean = float(np.mean(pv_inter)) if pv_inter else float("nan")
    print(f"  [per-voice] intra={pv_intra_mean:.4f} (n={len(pv_intra)})  "
          f"inter={pv_inter_mean:.4f} (n={len(pv_inter)})  "
          f"gap={pv_intra_mean - pv_inter_mean:.4f}", flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True, sharey=True)
    bins = np.linspace(-1, 1, 60)
    for ax, label, intra, inter in [
        (axes[0], "blended (whole-window)", blended_intra, blended_inter),
        (axes[1], "per-voice", pv_intra, pv_inter),
    ]:
        ax.hist(inter, bins=bins, alpha=0.55, density=True, label=f"inter (n={len(inter)})", color="#2a78d6")
        ax.hist(intra, bins=bins, alpha=0.55, density=True, label=f"intra (n={len(intra)})", color="#e34948")
        if inter:
            ax.axvline(np.mean(inter), color="#2a78d6", linestyle="--", linewidth=1)
        if intra:
            ax.axvline(np.mean(intra), color="#e34948", linestyle="--", linewidth=1)
        ax.set_title(label)
        ax.set_xlabel("centered cosine similarity")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("density")
    fig.suptitle(f"{args.piece} [{ckpt_label}] -- blended vs. per-voice pooling", fontweight="bold")
    fig.tight_layout()
    out_png = os.path.join(args.out_dir, f"per_voice_hist_{args.piece}_{ckpt_label}.png")
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved -> {out_png}")


if __name__ == "__main__":
    main()
