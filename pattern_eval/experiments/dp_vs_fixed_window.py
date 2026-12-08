#!/usr/bin/env python3
"""
Two things in one script, per user request (2026-09-03):
  1. Run the DP boundary discovery on the FINE-TUNED checkpoints (v25, v27),
     not just the pretrained tismir backbone -- every DP result up to now
     used tismir only.
  2. Direct PER-PIECE comparison: DP's Occ-F vs. the established 5-note
     fixed-window baseline's Occ-F, for the same checkpoint+piece -- not
     just aggregate means, so it's visible which specific pieces the DP
     actually helps or hurts relative to fixed windows.

Fixed-window side reuses run_window_level() (urpattern_eval_concatenated.py)
with n_notes=5 -- the exact pipeline that produced the established "5-note"
headline numbers elsewhere in this project, not a fresh reimplementation.
DP side reuses dp_boundary_discovery.py's note_embeddings/em_segment/score
at the confirmed-best penalty=0.5.
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import sys, os
import numpy as np

EVAL_ROOT = _P.EVAL_ROOT  # dataset/, checkpoints/, moemb/ -- see paths.py
# (repo code folders are on sys.path via paths.add_code_paths())
# (repo code folders are on sys.path via paths.add_code_paths())
import torch
torch.set_num_threads(int(os.environ.get("DVF_NUM_THREADS", "1")))

from urpattern_eval import load_model, load_pool, load_piece, auto_threshold, cluster_windows, true_patterns_for_mir_eval
from urpattern_eval_concatenated import run_window_level
from dp_boundary_discovery import note_embeddings, em_segment, segments_to_patterns, score, _KNOWN as DP_KNOWN
from qualifying_pieces import QUALIFYING_26

CKPTS = [(n, *DP_KNOWN[n]) for n in os.environ.get("DVF_CKPTS", "tismir,v25,v27").split(",")]
PENALTY = float(os.environ.get("DVF_PENALTY", "0.5"))


def main():
    pieces = sys.argv[1:] or QUALIFYING_26
    for ck_name, ck, ck_cfg in CKPTS:
        print(f"\n{'#'*78}\n# {ck_name}  (DP penalty={PENALTY})\n{'#'*78}", flush=True)
        model = load_model(ck, ck_cfg)
        # pretrain/tismir has no trained pool -- mean pooling; a fine-tuned
        # checkpoint (v25/v27) was trained with --pool attention, so load its
        # own attention gate to match how its "5-note" headline was produced.
        pool = None if ck_name == "tismir" else load_pool(ck)

        rows = []
        for p in pieces:
            row = {"piece": p, "dp_occ": None, "fw_occ": None}
            try:
                piece_dict = load_piece(p)
                H, ids, lookup, part_of = note_embeddings(model, piece_dict)
                if H is not None:
                    sim = H @ H.T
                    init_labels = np.array(cluster_windows(sim, auto_threshold(sim)))
                    segments, _ = em_segment(H, init_labels, part_of, penalty=PENALTY)
                    est = segments_to_patterns(segments, ids, lookup)
                    ref = true_patterns_for_mir_eval(piece_dict, p)
                    s = score(ref, est)
                    if s:
                        row["dp_occ"] = s[1]
            except Exception as e:
                print(f"    !!! DP {p}: {type(e).__name__}: {e}", flush=True)

            try:
                fw_result = run_window_level(model, pool, p, n_notes=5, report_path=None,
                                              retrieval_report_path=None, ckpt_label=ck_name)
                if fw_result and fw_result.get("eot"):
                    row["fw_occ"] = fw_result["eot"]["occurrence"]["f1"]
            except Exception as e:
                print(f"    !!! fixed-window {p}: {type(e).__name__}: {e}", flush=True)

            rows.append(row)
            dp_s = f"{row['dp_occ']:.3f}" if row["dp_occ"] is not None else "  - "
            fw_s = f"{row['fw_occ']:.3f}" if row["fw_occ"] is not None else "  - "
            delta = (row["dp_occ"] - row["fw_occ"]) if (row["dp_occ"] is not None and row["fw_occ"] is not None) else None
            delta_s = f"{delta:+.3f}" if delta is not None else "   - "
            flag = "" if delta is None else ("  <-- DP wins" if delta > 0.01 else
                                              "  <-- fixed-window wins" if delta < -0.01 else "  <-- tie")
            print(f"  {p:32s} DP={dp_s}  fixed5={fw_s}  delta={delta_s}{flag}", flush=True)

        both = [r for r in rows if r["dp_occ"] is not None and r["fw_occ"] is not None]
        if both:
            dp_wins = sum(1 for r in both if r["dp_occ"] - r["fw_occ"] > 0.01)
            fw_wins = sum(1 for r in both if r["fw_occ"] - r["dp_occ"] > 0.01)
            ties = len(both) - dp_wins - fw_wins
            print(f"\n{'='*78}\n{ck_name} SUMMARY  ({len(both)} pieces scored on both)\n{'='*78}")
            print(f"  mean DP Occ-F     = {np.mean([r['dp_occ'] for r in both]):.4f}")
            print(f"  mean fixed5 Occ-F = {np.mean([r['fw_occ'] for r in both]):.4f}")
            print(f"  DP wins: {dp_wins}   fixed-window wins: {fw_wins}   ties (within 0.01): {ties}")
        del model


if __name__ == "__main__":
    main()
