#!/usr/bin/env python3
"""
Fixed-window hierarchical clustering (Otsu threshold) -- the "Fixed" row for
the Clustering Algorithm comparison. This is the SAME methodology used for
every other result in this paper; it just runs it fresh across the full
26-piece qualifying set so Establishment/Occurrence/Three-layer is computed
with the CURRENT code (the ARI/pairwise-F1 numbers from the earlier
compare_clustering_*.py logs are from a 2026-07-27 run that predates
est_occ_thr_metrics being wired into run_window_level, so those logs never
got Est/Occ/3L -- this regenerates everything together, current code, for
direct comparison to sliding-window/novelty-curve/COSIATEC above).
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import sys, os
# (repo code folders are on sys.path via paths.add_code_paths())
from urpattern_eval_concatenated import load_model, load_pool, run_window_level
from qualifying_pieces import QUALIFYING_26

PRETRAIN_CKPT = _os.path.join(_P.PRETRAIN_HOME, "graph_edge_pretrain_dpitch_fixed/epoch27-step73927-val_loss2.5640.ckpt")
V19_CKPT = _P.run_path("40songs_1bar_v19/backbone_finetuned.ckpt")
DPITCH_CFG = _os.path.join(_P.PRETRAIN_HOME, "graph_edge_pretrain_dpitch_fixed/config.yaml")

OUT_DIR = _os.path.join(_P.ANALYSIS_OUT, "pattern_recognition/clustering_algorithm_comparison_26pieces/fixed")
BACKBONES = [("PRETRAIN", PRETRAIN_CKPT, "pretrain"), ("v19 fine-tuned", V19_CKPT, "v19")]

os.makedirs(OUT_DIR, exist_ok=True)

for backbone_label, ckpt, ckpt_label in BACKBONES:
    print(f"\n{'#'*70}\nLoading backbone: {backbone_label}\n{'#'*70}")
    model = load_model(ckpt, DPITCH_CFG)
    pool = load_pool(ckpt)
    for piece in QUALIFYING_26:
        print(f"\n{'='*70}\n{piece}, fixed 1.0beat -- {backbone_label}\n{'='*70}")
        label = ckpt_label + ("+attnpool" if pool is not None else "")
        report_path = f"{OUT_DIR}/{piece}_{ckpt_label}_1.0beat_report.txt"
        try:
            run_window_level(model, pool, piece, beat_len=1.0, show_per_motif=True,
                              ckpt_label=label, report_path=report_path)
        except Exception as e:
            print(f"  !!! FAILED: {piece} ({e})")
    del model

print("\nALL DONE")
