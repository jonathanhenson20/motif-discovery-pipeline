#!/usr/bin/env python3
"""
Extends compare_pretrain_v19_concatenated.py's concatenated-voice comparison
from {Bach-Invention1, Bach-Invention11} to the 24 genuinely polyphonic
pieces in the 26-piece qualifying set (excludes Bach-CelloSuite1-3Courante
and Debussy-Syrinx, both single-line pieces). Same recipe, same checkpoints,
one output directory per piece so it can be parsed the same way as the
original 2-piece run.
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
OUT_BASE = _os.path.join(_P.HOME_ANALYSIS_OUT, "pattern_recognition/contrastive/pretrain_vs_v19_polyphonic_24pieces/urpattern_eval_concatenated")

PIECES = ["Bach-Invention11", "Bach-Invention1", "Bach-wtc2f02", "Bach-wtc2f05",
          "Bach-wtc2f15", "Bach-wtc2f16", "Bach-wtc2f23", "Beethoven-quartet14-1",
          "Beethoven-quartet14-7", "Beethoven-quartet15-2", "Byrd-Ave_verum_corpus",
          "Corelli-op3-2-4", "Corelli-op3-3-3", "Corelli-op3-4-2",
          "Hindemith-LudusTonalis-1-arr", "Josquin-El_grillo",
          "Josquin-Missa_Pange_Lingua_I(half)", "Monteverdi-coppini3",
          "Mozart-ClarinetQuintet-K581-3", "Mozart-K465-SQ19-3",
          "Prokofiev-VisionFugitives-3", "Schubert-Trio", "Scriabin-op11no1",
          "haydn-op77n1-03"]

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
