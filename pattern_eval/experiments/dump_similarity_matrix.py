#!/usr/bin/env python3
"""
One-off: dump the raw note-window similarity matrix + cluster assignments
for a single piece as plain text, for sending outside the pipeline (e.g. to
a collaborator who wants to see the model's actual output, not a
visualization). Everything downstream (run_window_level, report .txt files)
already discards the sim matrix after clustering -- this recomputes it the
same way (5-note windows, tismir checkpoint by default) and writes it out.

Usage:
    python dump_similarity_matrix.py Bach-CelloSuite1-3Courante
    python dump_similarity_matrix.py Bach-CelloSuite1-3Courante --n-notes 5 --ckpt v27

Writes two files into --out-dir:
  {piece}_similarity_matrix.txt   -- NxN matrix, space-separated, 4 decimals
  {piece}_clustering.txt          -- window index, tag, true motif (if any), cluster id
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import sys, os, argparse
import numpy as np
import torch
torch.set_num_threads(1)

# --- patched for local_eval_bundle: resolve paths against $EVAL_ROOT ---
EVAL_ROOT = _P.EVAL_ROOT  # dataset/, checkpoints/, moemb/ -- see paths.py
# (repo code folders are on sys.path via paths.add_code_paths())
from urpattern_eval import (
    load_model, load_piece, load_annotations, auto_threshold, cluster_windows, DEVICE,
)
from urpattern_eval_concatenated import concatenate_parts, build_graph, make_note_count_windows, make_windows
from torch_geometric.data import Batch

_CK = os.path.join(EVAL_ROOT, "checkpoints")
_TISMIR_CFG = os.path.join(_CK, "tismir", "config.yaml")
CKPTS = {
    "tismir": (os.path.join(_CK, "tismir", "epoch37-step357826-val_loss3.4517.ckpt"), _TISMIR_CFG),
    "v24":    (os.path.join(_CK, "v24", "backbone_finetuned.ckpt"), _TISMIR_CFG),
    "v25":    (os.path.join(_CK, "v25", "backbone_finetuned.ckpt"), _TISMIR_CFG),
    "v26":    (os.path.join(_CK, "v26", "backbone_finetuned.ckpt"), _TISMIR_CFG),
    "v27":    (os.path.join(_CK, "v27", "backbone_finetuned.ckpt"), _TISMIR_CFG),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("piece")
    ap.add_argument("--ckpt", default="tismir", choices=list(CKPTS))
    ap.add_argument("--n-notes", type=int, default=None,
                    help="note-count windows (e.g. 5 for 5-note, 1 for 1-note). "
                         "Mutually exclusive with --bar-len.")
    ap.add_argument("--bar-len", type=int, default=None,
                    help="bar windows (e.g. 1 for 1-bar). Mutually exclusive with --n-notes.")
    ap.add_argument("--min-fraction", type=float, default=0.3)
    ap.add_argument("--context", choices=["piece", "measure"], default="piece",
                    help="graph context each note's embedding is read from. "
                         "'piece' (default): one graph for the whole concatenated "
                         "piece, so every note sees the model's full ~4-bar edge "
                         "reach. 'measure': a separate graph per (part-)measure, so "
                         "a note is padded ONLY by the other notes in its own "
                         "measure -- less context, no cross-measure bleed. A "
                         "measure with a single note is still a lone node under "
                         "'measure'.")
    ap.add_argument("--out-dir", default=".")
    args = ap.parse_args()
    if args.n_notes is None and args.bar_len is None:
        args.n_notes = 1   # project default as of 2026-08-31 (was 5)
    if args.n_notes is not None and args.bar_len is not None:
        ap.error("pass only one of --n-notes / --bar-len")
    window_tag = f"{args.n_notes}note" if args.n_notes is not None else f"{args.bar_len}bar"
    if args.context == "measure":
        window_tag += "_measurepad"

    ckpt_path, cfg_path = CKPTS[args.ckpt]
    if not os.path.exists(ckpt_path):
        sys.exit(f"checkpoint for '{args.ckpt}' not in bundle: {ckpt_path}\n"
                 f"(local_eval_bundle ships tismir/v24/v25 only; for v26/v27 train "
                 f"locally and drop backbone_finetuned.ckpt into checkpoints/{args.ckpt}/)")
    model = load_model(ckpt_path, cfg_path)

    piece_dict = load_piece(args.piece)
    note_to_motif = load_annotations(args.piece)
    concat_dict, *_ = concatenate_parts(piece_dict)
    if args.n_notes is not None:
        windows = make_note_count_windows(concat_dict, n_notes=args.n_notes)
    else:
        windows = make_windows(concat_dict, bar_len=args.bar_len)

    # Encode graphs, then slice+pool per window -- see run_window_level's
    # identical fix (urpattern_eval_concatenated.py, 2026-08-31) for why
    # per-window build_graph(snippet) is wrong (a 1-note window would
    # otherwise be a single node with no edges at all).
    #   --context piece   : one graph for the whole concatenated piece
    #   --context measure : one graph per (part-)measure; a note is padded
    #                       only by its own measure's other notes
    def _encode(data):
        with torch.no_grad():
            return model._shared_step(Batch.from_data_list([data]).to(DEVICE), infer=True)["h"]

    midi_to_emb = {}
    if args.context == "piece":
        whole_data = build_graph(concat_dict)
        if whole_data is None or not hasattr(whole_data, "midi_idx") or whole_data.midi_idx is None:
            print("no usable whole-piece graph"); sys.exit(1)
        h_whole = _encode(whole_data)
        for r, m in enumerate(whole_data.midi_idx.tolist()):
            midi_to_emb[int(m)] = h_whole[r].cpu().numpy()
    else:
        n_lone = 0
        for meas in concat_dict["measures"]:
            if not meas["notes"]:
                continue
            if len(meas["notes"]) == 1:
                n_lone += 1
            one = {"name": concat_dict["name"], "metadata": {},
                   "measures": [{"start": 0.0, "dur": float(meas.get("dur", 4)),
                                 "num": 1, "notes": [dict(n) for n in meas["notes"]]}]}
            data = build_graph(one)
            if data is None or not hasattr(data, "midi_idx") or data.midi_idx is None:
                continue
            h = _encode(data)
            for r, mi in enumerate(data.midi_idx.tolist()):
                midi_to_emb[int(mi)] = h[r].cpu().numpy()
        print(f"--context measure: {len(concat_dict['measures'])} measures encoded, "
              f"{n_lone} with a single note (lone-node embedding)")

    tags, embeddings, true_labels = [], [], []
    for tag, snippet in windows:
        window_embs = [midi_to_emb[n["midi_idx"]] for m in snippet["measures"] for n in m["notes"]
                       if n["midi_idx"] in midi_to_emb]
        if not window_embs:
            continue
        emb = np.mean(window_embs, axis=0)   # same mean-pool convention as the main pipeline

        counts, total = {}, 0
        for m in snippet["measures"]:
            for n in m["notes"]:
                total += 1
                for label in note_to_motif.get(n["midi_idx"], []):
                    counts[label] = counts.get(label, 0) + 1
        best = None
        if counts and total > 0:
            cand = max(counts, key=counts.get)
            if counts[cand] / total >= args.min_fraction:
                best = cand

        tags.append(str(tag))   # make_windows (bar-based) yields int tags, unlike make_note_count_windows's "n0" strings
        embeddings.append(emb)
        true_labels.append(best)

    emb = np.stack(embeddings)
    emb_c = emb - emb.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(emb_c, axis=1, keepdims=True); norms[norms == 0] = 1.0
    emb_norm = emb_c / norms
    sim = emb_norm @ emb_norm.T

    threshold = auto_threshold(sim)
    cluster_labels = cluster_windows(sim, threshold)

    # Reorder everything by cluster (ties broken by original time order) so the
    # block-diagonal structure -- which windows the model actually grouped --
    # is visible just by scanning the matrix, instead of being scattered across
    # the original time-ordered rows/cols.
    order = sorted(range(len(tags)), key=lambda i: (cluster_labels[i], i))
    sim_sorted = sim[np.ix_(order, order)]
    tags_sorted = [tags[i] for i in order]
    true_sorted = [true_labels[i] for i in order]
    cluster_sorted = [cluster_labels[i] for i in order]

    n = len(tags_sorted)
    row_label_w = max(len(t) for t in tags_sorted) + 1
    sim_path = os.path.join(args.out_dir, f"{args.piece}_{window_tag}_similarity_matrix.txt")
    with open(sim_path, "w") as f:
        f.write(f"# {args.piece}  n_windows={n}  ckpt={args.ckpt}  window={window_tag}\n")
        f.write(f"# Rows/cols sorted by discovered cluster (see {args.piece}_{window_tag}_clustering.txt "
                f"for cluster id + true motif per row, in this SAME sorted order).\n")
        f.write(f"# Values are cosine similarity in mean-centred embedding space, 2 decimals.\n")
        f.write(f"# Column header uses the SAME window tags as the row labels (not position index) -- "
                f"col i and row i always refer to the same window.\n")
        f.write(" " * row_label_w + "".join(f"{t:>6}" for t in tags_sorted) + "\n")
        for r in range(n):
            row_vals = "".join(f"{sim_sorted[r, c]:6.2f}" for c in range(n))
            f.write(f"{tags_sorted[r]:>{row_label_w}}{row_vals}\n")

    # CSV companion -- fixed-width space-padded text only lines up in a
    # monospace-font, no-wrap viewer; a wide matrix (e.g. 370 columns for
    # 1-note windows) will visibly misalign the moment an editor wraps the
    # line or uses a proportional font. A spreadsheet app renders CSV as a
    # proper grid regardless, so this sidesteps the whole class of problem.
    csv_path = os.path.join(args.out_dir, f"{args.piece}_{window_tag}_similarity_matrix.csv")
    with open(csv_path, "w") as f:
        f.write("," + ",".join(tags_sorted) + "\n")
        for r in range(n):
            f.write(tags_sorted[r] + "," + ",".join(f"{sim_sorted[r, c]:.2f}" for c in range(n)) + "\n")

    # companion ASCII heatmap: one character per cell, coarse density bins --
    # for large matrices (e.g. 1-note windows, 300+ rows) this is far easier
    # to visually scan for block structure than exact numbers ever would be.
    bins = " .:-=+*#%@"   # low -> high similarity
    def to_char(v):
        idx = int(np.clip((v + 1) / 2 * (len(bins) - 1), 0, len(bins) - 1))
        return bins[idx]
    heat_path = os.path.join(args.out_dir, f"{args.piece}_{window_tag}_similarity_heatmap.txt")
    with open(heat_path, "w") as f:
        f.write(f"# {args.piece}  n_windows={n}  ckpt={args.ckpt}  window={window_tag}\n")
        f.write(f"# Same row/col order as the sorted similarity matrix (by cluster). "
                f"Density scale, low->high: '{bins}'\n")
        f.write(f"# Look for solid blocks along the diagonal -- each block is one discovered cluster.\n")
        for r in range(n):
            f.write("".join(to_char(sim_sorted[r, c]) for c in range(n)) + "\n")

    clust_path = os.path.join(args.out_dir, f"{args.piece}_{window_tag}_clustering.txt")
    with open(clust_path, "w") as f:
        f.write(f"# {args.piece}  ckpt={args.ckpt}  window={window_tag}  otsu_threshold={threshold:.4f}\n")
        f.write(f"# Sorted by cluster -- SAME row order as the similarity matrix / heatmap files.\n")
        f.write(f"{'idx':>4} {'window':>10} {'true_motif':>10} {'cluster':>7}\n")
        for i, (tag, tl, cl) in enumerate(zip(tags_sorted, true_sorted, cluster_sorted)):
            f.write(f"{i:4d} {tag:>10} {str(tl) if tl is not None else '-':>10} {cl:7d}\n")

    print(f"wrote {sim_path}  ({n}x{n}, sorted by cluster)")
    print(f"wrote {csv_path}  (open in Excel/Sheets for guaranteed grid alignment)")
    print(f"wrote {heat_path}")
    print(f"wrote {clust_path}")


if __name__ == "__main__":
    main()
