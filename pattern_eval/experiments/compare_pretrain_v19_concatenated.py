#!/usr/bin/env python3
"""
Fills a real gap in the polyphony-handling comparison: every existing
concatenated-voice report (urpattern_eval_concatenated.py) was run against
v19 -- a genuine pretrain-checkpoint concatenated run has never actually
happened (the old files under pretrain_dpitch_fixed/urpattern_eval_concatenated/
that LOOK like a pretrain run are mislabeled v19 output from the
full_report_header hardcoding bug fixed 2026-07-28). This runs both
checkpoints for real, with the corrected ckpt_label, on the same 2 pieces
used for the plain-windowed and split-by-part comparisons.
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import sys
# (repo code folders are on sys.path via paths.add_code_paths())
import os
from urpattern_eval import load_model, load_pool
from urpattern_eval_concatenated import run_window_level

CFG = _os.path.join(_P.PRETRAIN_HOME, "graph_edge_pretrain_dpitch_fixed/config.yaml")
PRETRAIN_CKPT = _os.path.join(_P.PRETRAIN_HOME, "graph_edge_pretrain_dpitch_fixed/epoch27-step73927-val_loss2.5640.ckpt")
V19_CKPT = _P.run_path("40songs_1bar_v19/backbone_finetuned.ckpt")
OUT_BASE = _os.path.join(_P.HOME_ANALYSIS_OUT, "pattern_recognition/contrastive/pretrain_vs_v19_polyphonic/urpattern_eval_concatenated")

PIECES = ["Bach-Invention1", "Bach-Invention11"]

CHECKPOINTS = [
    ("pretrain", PRETRAIN_CKPT, None),   # no trained pool -- mean pooling
    ("v19", V19_CKPT, V19_CKPT),
]

for piece in PIECES:
    piece_dir = f"{OUT_BASE}/{piece}"
    os.makedirs(piece_dir, exist_ok=True)
    for label, ckpt_path, pool_ckpt_path in CHECKPOINTS:
        print(f"\n{'='*60}\n{piece} -- {label} (concatenated)\n{'='*60}")
        model = load_model(ckpt_path, cfg_path=CFG)
        pool = load_pool(pool_ckpt_path) if pool_ckpt_path is not None else None
        run_window_level(
            model, pool, piece,
            beat_len=1.0,
            report_path=f"{piece_dir}/{piece}_{label}_1.0beat_report.txt",
            retrieval_report_path=f"{piece_dir}/{piece}_{label}_1.0beat_retrieval_report.txt",
            ckpt_label=f"{label}" + ("+attnpool" if pool is not None else ""),
        )

print("\nALL DONE")
