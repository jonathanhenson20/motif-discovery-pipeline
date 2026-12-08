#!/usr/bin/env python3
"""
Concatenated voice handling, pretrain + v19, across 1-beat, 1-bar-fixed, and
2-bar windows -- the beat/bar-based conditions for the motif-boundary
matching analysis (note-count conditions handled separately via
compare_pretrain_v19_concatenated_5notes_26pieces.py's pattern, since 1-bar
sliding isn't included here: it varies overlap, a separate axis from window
size, and isn't needed to test the size-matching hypothesis).

All 26 qualifying pieces (concatenation is a no-op for the 2 monophonic
ones, so no need to special-case them out).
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

PIECES = [
    "Bach-CelloSuite1-3Courante", "Bach-Invention1", "Bach-Invention11", "Bach-wtc2f02",
    "Bach-wtc2f05", "Bach-wtc2f15", "Bach-wtc2f16", "Bach-wtc2f23",
    "Beethoven-quartet14-1", "Beethoven-quartet14-7", "Beethoven-quartet15-2",
    "Byrd-Ave_verum_corpus", "Corelli-op3-2-4", "Corelli-op3-3-3", "Corelli-op3-4-2",
    "Debussy-Syrinx", "Hindemith-LudusTonalis-1-arr", "Josquin-El_grillo",
    "Josquin-Missa_Pange_Lingua_I(half)", "Monteverdi-coppini3",
    "Mozart-ClarinetQuintet-K581-3", "Mozart-K465-SQ19-3", "Prokofiev-VisionFugitives-3",
    "Schubert-Trio", "Scriabin-op11no1", "haydn-op77n1-03",
]

CHECKPOINTS = [
    ("pretrain", PRETRAIN_CKPT, None),
    ("v19", V19_CKPT, V19_CKPT),
]

CONDITIONS = [
    ("beat1_concatenated", dict(beat_len=1.0), "1.0beat"),
    ("bar1_concatenated", dict(bar_len=1), "1bar"),
    ("bar2_concatenated", dict(bar_len=2), "2bar"),
]

for out_subdir, window_kwargs, tag in CONDITIONS:
    out_base = f"{_P.ANALYSIS_OUT}/pattern_recognition/window_size_sweep/{out_subdir}"
    for piece in PIECES:
        piece_dir = f"{out_base}/{piece}"
        os.makedirs(piece_dir, exist_ok=True)
        for label, ckpt_path, pool_ckpt_path in CHECKPOINTS:
            print(f"\n{'='*60}\n{piece} -- {label} (concatenated, {tag})\n{'='*60}")
            model = load_model(ckpt_path, cfg_path=CFG)
            pool = load_pool(pool_ckpt_path) if pool_ckpt_path is not None else None
            run_window_level(
                model, pool, piece,
                report_path=f"{piece_dir}/{piece}_{label}_{tag}_report.txt",
                retrieval_report_path=f"{piece_dir}/{piece}_{label}_{tag}_retrieval_report.txt",
                ckpt_label=f"{label}" + ("+attnpool" if pool is not None else ""),
                **window_kwargs,
            )

print("\nALL DONE")
