#!/usr/bin/env python3
"""
v17 (mean pooling, fine-tuned) concatenated-voice polyphony eval, 24
genuinely polyphonic pieces. Companion to
compare_pretrain_v19_concatenated_24pieces.py (pretrain + v19). Only v17 is
run here -- pretrain's concatenated numbers already exist from that run.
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
V17_CKPT = _P.run_path("40songs_1bar_v17/backbone_finetuned.ckpt")
OUT_BASE = _os.path.join(_P.HOME_ANALYSIS_OUT, "pattern_recognition/contrastive/v17_polyphonic_24pieces/urpattern_eval_concatenated")

PIECES = ["Bach-Invention11", "Bach-Invention1", "Bach-wtc2f02", "Bach-wtc2f05",
          "Bach-wtc2f15", "Bach-wtc2f16", "Bach-wtc2f23", "Beethoven-quartet14-1",
          "Beethoven-quartet14-7", "Beethoven-quartet15-2", "Byrd-Ave_verum_corpus",
          "Corelli-op3-2-4", "Corelli-op3-3-3", "Corelli-op3-4-2",
          "Hindemith-LudusTonalis-1-arr", "Josquin-El_grillo",
          "Josquin-Missa_Pange_Lingua_I(half)", "Monteverdi-coppini3",
          "Mozart-ClarinetQuintet-K581-3", "Mozart-K465-SQ19-3",
          "Prokofiev-VisionFugitives-3", "Schubert-Trio", "Scriabin-op11no1",
          "haydn-op77n1-03"]

for piece in PIECES:
    piece_dir = f"{OUT_BASE}/{piece}"
    os.makedirs(piece_dir, exist_ok=True)
    print(f"\n{'='*60}\n{piece} -- v17 (concatenated)\n{'='*60}")
    model = load_model(V17_CKPT, cfg_path=CFG)
    pool = None  # mean pooling -- v17 has no trained attention gate
    run_window_level(
        model, pool, piece,
        beat_len=1.0,
        report_path=f"{piece_dir}/{piece}_v17_1.0beat_report.txt",
        retrieval_report_path=f"{piece_dir}/{piece}_v17_1.0beat_retrieval_report.txt",
        ckpt_label="v17",
    )

print("\nALL DONE")
