"""
checkpoint_gap_compare.py

Isolates how much of a piece's intra/inter-motif gap change is attributable
to the CHECKPOINT alone, by running motif_multiscale_sweep.py's
compute_intra_inter_gap on multiple checkpoints back to back with IDENTICAL
windowing (the new sounding-note sliding windows). The old v9 archive
reports (analysis_out/pattern_recognition/contrastive/contrastive_dpitch_v9)
used the old onset-only, non-sliding make_beat_windows, so comparing those
numbers directly against a v12 run on the new windowing confounds the
checkpoint change with the windowing change -- this holds windowing fixed
and only swaps the checkpoint, so any gap difference is attributable to the
checkpoint alone.

Usage:
    python checkpoint_gap_compare.py \
        --ckpts v9:~/contrastive/runs/40songs_1bar_dpitch_v9/backbone_finetuned.ckpt,v12:~/contrastive/runs/40songs_1bar_v12/backbone_finetuned.ckpt \
        --pieces Bach-CelloSuite1-3Courante,Debussy-Syrinx \
        --out-dir ~/analysis_out/pattern_recognition/multiscale_sweep
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import os
import sys
import csv
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import urpattern_eval as U
import motif_multiscale as MM
from motif_multiscale_sweep import compute_intra_inter_gap, DEFAULT_PIECES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", required=True,
                     help="comma-separated name:path pairs, e.g. v9:/path/to/v9.ckpt,v12:/path/to/v12.ckpt")
    ap.add_argument("--pieces", default=",".join(DEFAULT_PIECES))
    ap.add_argument("--pad-beats", type=float, default=4.0)
    ap.add_argument("--out-dir", default=_os.path.join(_P.HOME_ANALYSIS_OUT, "pattern_recognition/multiscale_sweep"))
    args = ap.parse_args()

    ckpts = []
    for pair in args.ckpts.split(","):
        name, path = pair.split(":", 1)
        ckpts.append((name.strip(), os.path.expanduser(path.strip())))
    pieces = [p.strip() for p in args.pieces.split(",") if p.strip()]

    os.makedirs(args.out_dir, exist_ok=True)
    rows = []

    # load pieces/annotations once, reuse across checkpoints
    piece_cache = {}
    for piece_name in pieces:
        piece_dict = U.load_piece(piece_name)
        piece_dict = U.drop_pickup_measure(piece_dict)
        note_to_motif = U.load_annotations(piece_name)
        bar_beats = MM.infer_bar_beats(piece_dict)
        piece_cache[piece_name] = (piece_dict, note_to_motif, bar_beats)

    for ckpt_name, ckpt_path in ckpts:
        print(f"=== checkpoint {ckpt_name} ({ckpt_path}) ===", flush=True)
        model = U.load_model(ckpt_path)
        for piece_name in pieces:
            piece_dict, note_to_motif, bar_beats = piece_cache[piece_name]
            print(f"  {piece_name} (bar_beats={bar_beats})...", flush=True)
            gap = compute_intra_inter_gap(model, piece_dict, note_to_motif, bar_beats, pad_beats=args.pad_beats)
            row = {"checkpoint": ckpt_name, "piece": piece_name, "bar_beats": bar_beats}
            row.update(gap or {"n_windows": 0, "intra_mean": None, "inter_mean": None, "gap": None,
                                "n_intra_pairs": 0, "n_inter_pairs": 0})
            rows.append(row)
            print(f"    gap={row.get('gap')}", flush=True)

    out_csv = os.path.join(args.out_dir, "checkpoint_gap_compare.csv")
    with open(out_csv, "w", newline="") as f:
        fieldnames = ["checkpoint", "piece", "bar_beats", "n_windows", "intra_mean", "inter_mean", "gap",
                      "n_intra_pairs", "n_inter_pairs"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved -> {out_csv}")


if __name__ == "__main__":
    main()
