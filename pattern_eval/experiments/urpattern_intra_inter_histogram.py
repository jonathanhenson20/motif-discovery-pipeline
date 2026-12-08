#!/usr/bin/env python3
"""
urpattern_intra_inter_histogram.py

Direct visual check of embedding-space separability: histograms of
intra-motif vs. inter-motif centered cosine similarity (the same
computation urpattern_eval.py's evaluate() already does, just visualized
as full distributions instead of collapsed to a mean/gap number), for two
checkpoints side by side (e.g. pretrained vs. after contrastive fine-
tuning). Answers "is there a real bimodal split, or one blurred continuous
distribution" directly, rather than inferring it from clustering
instability -- see conversation.

Usage:
    python urpattern_intra_inter_histogram.py --piece Bach-CelloSuite1-3Courante \
        --ckpt /home/jhenson3/runs/graph_edge_pretrain_dpitch/epoch31-step84231-val_loss2.5983.ckpt \
        --ckpt /home/jhenson3/contrastive/runs/40songs_1bar_v12/backbone_finetuned.ckpt \
        --labels pretrained v12 \
        --out-dir ~/analysis_out/pattern_recognition/urpattern_intra_inter_histogram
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--piece", required=True)
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", default=None)
    ap.add_argument("--beat_len", type=float, default=1.0)
    ap.add_argument("--out-dir", default=_os.path.join(_P.HOME_ANALYSIS_OUT, "pattern_recognition/urpattern_intra_inter_histogram"))
    ap.add_argument("--cfgs", nargs="+", default=None,
                     help="Per-checkpoint config.yaml matching that checkpoint's backbone "
                          "architecture, aligned with --ckpt; pass '-' for checkpoints using "
                          "the default (no dpitch field). Required for dpitch-aware checkpoints "
                          "(v17+ use ~/runs/graph_edge_pretrain_dpitch_fixed/config.yaml) -- "
                          "see urpattern_eval.py's load_model() docstring for why.")
    args = ap.parse_args()
    labels = args.labels or [os.path.basename(os.path.dirname(os.path.abspath(c))) for c in args.ckpt]
    assert len(labels) == len(args.ckpt)
    cfg_paths = args.cfgs or ["-"] * len(args.ckpt)
    assert len(cfg_paths) == len(args.ckpt), "--cfgs must align 1:1 with --ckpt (use '-' for default)"

    os.makedirs(args.out_dir, exist_ok=True)

    piece_dict = U.load_piece(args.piece)
    piece_dict = U.drop_pickup_measure(piece_dict)
    note_to_motif = U.load_annotations(args.piece)

    windows = U.make_beat_windows(piece_dict, beat_len=args.beat_len)
    window_snippets = [s for _, s in windows]
    part_motifs = [U.dominant_motifs_per_part(s, note_to_motif) for s in window_snippets]

    fig, axes = plt.subplots(1, len(args.ckpt), figsize=(6 * len(args.ckpt), 4), sharex=True, sharey=True)
    if len(args.ckpt) == 1:
        axes = [axes]

    results = {}
    for ax, ckpt, label, cfg_path in zip(axes, args.ckpt, labels, cfg_paths):
        print(f"  [{label}] loading {ckpt}", flush=True)
        model = U.load_model(ckpt, cfg_path=None if cfg_path == "-" else cfg_path)
        embeddings = np.array([U.get_embedding(model, s) for s in window_snippets])
        sim, intra_sims, inter_sims, null_sims = U.evaluate_with_null(embeddings, part_motifs, center=True)
        results[label] = {"intra_mean": float(np.mean(intra_sims)) if intra_sims else float("nan"),
                           "inter_mean": float(np.mean(inter_sims)) if inter_sims else float("nan"),
                           "null_mean": float(np.mean(null_sims)) if null_sims else float("nan"),
                           "n_intra": len(intra_sims), "n_inter": len(inter_sims), "n_null": len(null_sims)}
        print(f"  [{label}] intra: mean={results[label]['intra_mean']:.4f} n={len(intra_sims)}  "
              f"inter: mean={results[label]['inter_mean']:.4f} n={len(inter_sims)}  "
              f"null(motif-vs-background): mean={results[label]['null_mean']:.4f} n={len(null_sims)}", flush=True)

        bins = np.linspace(-1, 1, 60)
        ax.hist(inter_sims, bins=bins, alpha=0.5, density=True, label=f"inter (n={len(inter_sims)})", color="#2a78d6")
        ax.hist(intra_sims, bins=bins, alpha=0.5, density=True, label=f"intra (n={len(intra_sims)})", color="#e34948")
        if null_sims:
            ax.hist(null_sims, bins=bins, alpha=0.5, density=True, label=f"null (n={len(null_sims)})", color="#5aa469")
            ax.axvline(np.mean(null_sims), color="#5aa469", linestyle="--", linewidth=1)
        ax.axvline(np.mean(inter_sims), color="#2a78d6", linestyle="--", linewidth=1)
        ax.axvline(np.mean(intra_sims), color="#e34948", linestyle="--", linewidth=1)
        ax.set_title(label)
        ax.set_xlabel("centered cosine similarity")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("density")
    fig.suptitle(f"{args.piece} -- intra vs inter vs null (motif-vs-background) similarity distributions", fontweight="bold")
    fig.tight_layout()

    # label set in the filename -- without this, any two runs with a
    # different --ckpt/--labels selection on the same piece silently
    # overwrite each other's plot (confirmed: the 9-checkpoint full-lineage
    # plot got clobbered by a later 3-checkpoint focused-comparison run).
    # Falls back to a count + hash once the joined labels would blow past
    # the filesystem's ~255-char filename limit (confirmed: a real 40-
    # checkpoint run crashed at the final savefig with ENAMETOOLONG --
    # all the actual data had already been computed and printed by then).
    ckpt_set_tag = "_".join(labels)
    if len(ckpt_set_tag) > 120:
        ckpt_set_tag = f"{len(labels)}ckpts_{abs(hash(ckpt_set_tag)) % 10**8}"
    out_png = os.path.join(args.out_dir, f"intra_inter_hist_{args.piece}_{ckpt_set_tag}.png")
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved -> {out_png}")


if __name__ == "__main__":
    main()
