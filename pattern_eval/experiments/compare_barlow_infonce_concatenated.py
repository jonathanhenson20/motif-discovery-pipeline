#!/usr/bin/env python3
"""
Concatenated-voice InfoNCE (v19) vs Barlow Twins (v19_barlow) comparison,
on 3 polyphonic pieces spanning a range of voice counts. Reuses
urpattern_eval_concatenated.py's run_window_level (voice re-timing +
windowing + clustering + scoring) unchanged for both checkpoints, so the
only difference between the two reports per piece is the checkpoint itself.

Both checkpoints were trained with --pool attention, so both need their own
pool_state_dict loaded from their own backbone_finetuned.ckpt (not each
other's).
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
INFONCE_CKPT = _P.run_path("40songs_1bar_v19/backbone_finetuned.ckpt")
BARLOW_CKPT = _P.run_path("40songs_1bar_v19_barlow/backbone_finetuned.ckpt")
OUT_BASE = _os.path.join(_P.HOME_ANALYSIS_OUT, "pattern_recognition/contrastive/barlow_vs_infonce_concatenated")

# 3 pieces spanning a range of voice counts, drawn from
# urpattern_eval_concatenated.py's own ALL_POLYPHONIC_PIECES list.
PIECES = [
    "Bach-Invention1",         # 2 parts
    "Corelli-op3-1-2",         # 3 parts
    "Beethoven-quartet14-1",   # 4 parts
]

CHECKPOINTS = [
    ("v19_infonce", INFONCE_CKPT),
    ("v19_barlow", BARLOW_CKPT),
]

for piece in PIECES:
    piece_dir = f"{OUT_BASE}/{piece}"
    os.makedirs(piece_dir, exist_ok=True)
    for label, ckpt_path in CHECKPOINTS:
        print(f"\n{'='*60}\n{piece} -- {label}\n{'='*60}")
        model = load_model(ckpt_path, cfg_path=CFG)
        pool = load_pool(ckpt_path)
        run_window_level(
            model, pool, piece,
            beat_len=1.0,
            report_path=f"{piece_dir}/{piece}_{label}_1.0beat_report.txt",
            retrieval_report_path=f"{piece_dir}/{piece}_{label}_1.0beat_retrieval_report.txt",
            ckpt_label=f"{label}+attnpool",
        )

print("\nALL DONE")
