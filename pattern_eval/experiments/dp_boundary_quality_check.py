#!/usr/bin/env python3
"""
Direct test of a specific worry (2026-09-04): does MIN_LEN=5's Occ-F gain
come from genuinely better motif BOUNDARIES, or from "blurring" -- coarser
segments that spill past a true motif's real start/end but still happen to
clear mir_eval's occurrence-overlap bar (or, worse, score well because a
duration/rhythm shortcut correlates with segment length)?

Reuses dp_debug_one_piece.py's own per-segment "overlap fraction with the
best-matching TRUE motif span" definition (already validated/used for manual
inspection there) but aggregates it across all 26 pieces and across every
MIN_LEN value being compared, instead of eyeballing one piece at a time.

overlap_frac for one DP segment [j,i) = (notes it shares with its best-
matching true span) / (its own length). 1.0 = the segment sits entirely
inside a true span; 0.0 = no overlap with any true span at all. If MIN_LEN=5
is genuinely finding better boundaries, mean overlap_frac should hold steady
or IMPROVE as MIN_LEN increases alongside Occ-F -- if it degrades, the Occ-F
gain is suspect (segments getting bigger/lower-precision but somehow still
scoring, or the metric rewarding size rather than the segmentation itself
getting better).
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
torch.set_num_threads(int(os.environ.get("DBQ_NUM_THREADS", "1")))

from urpattern_eval import load_model, load_piece, auto_threshold, cluster_windows
from dp_boundary_discovery import note_embeddings, em_segment_multi_restart, _KNOWN as DP_KNOWN
from dp_debug_one_piece import true_motif_spans
from qualifying_pieces import QUALIFYING_26

CKPTS = [(n, *DP_KNOWN[n]) for n in os.environ.get("DBQ_CKPTS", "tismir").split(",")]
MIN_LENS = [int(x) for x in os.environ.get("DBQ_MIN_LENS", "2,3,4,5,6").split(",")]
PENALTY = float(os.environ.get("DBQ_PENALTY", "0.5"))
RESTART_OFFSETS = [float(x) for x in os.environ.get("DBQ_RESTART_OFFSETS", "-0.1,-0.05,0.0,0.05,0.1").split(",")]


def overlap_fracs_for_piece(segments, true_spans):
    """Two overlap fractions per DP segment, both against whichever true span
    shares the MOST raw overlap with it (same best-match rule as
    dp_debug_one_piece.py's printout):
      precision_frac = overlap / segment's own length   -- "how much of this
        segment is real motif content" -- PENALIZED by padding a segment
        with extra notes beyond the true span, even if it still fully
        contains that span (mechanically: same numerator, bigger denominator).
      recall_frac    = overlap / true span's own length -- "how much of the
        true motif did this segment actually recover" -- NOT penalized by
        extra padding, only by actually missing part of the true span.
    Added 2026-09-04 specifically to separate "MIN_LEN=5's segments are
    genuinely less PRECISE" (confirmed: precision_frac degrades monotonically
    with MIN_LEN) from "...and that's why Occ-F still improves" (only true if
    recall_frac holds up or improves at the same time -- a real
    precision/recall trade, not an artifact)."""
    precision_fracs, recall_fracs = [], []
    for (j, i, k) in segments:
        best_overlap, best_span_len = 0, 1
        for (tj, ti, tlabel) in true_spans:
            ov = max(0, min(i, ti) - max(j, tj))
            if ov > best_overlap:
                best_overlap, best_span_len = ov, max(1, ti - tj)
        precision_fracs.append(best_overlap / max(1, i - j))
        recall_fracs.append(best_overlap / best_span_len)
    return precision_fracs, recall_fracs


def main():
    pieces = sys.argv[1:] or QUALIFYING_26
    for ck_name, ck, ck_cfg in CKPTS:
        print(f"\n{'#'*72}\n# {ck_name}\n{'#'*72}", flush=True)
        model = load_model(ck, ck_cfg)

        cache = {}
        for p in pieces:
            try:
                piece_dict = load_piece(p)
                H, ids, lookup, part_of = note_embeddings(model, piece_dict)
                if H is None:
                    continue
                sim = H @ H.T
                true_spans = true_motif_spans(piece_dict, ids, lookup, p)
                cache[p] = (H, ids, lookup, sim, part_of, true_spans)
            except Exception as e:
                print(f"    !!! {p}: {type(e).__name__}: {e}", flush=True)
        del model

        print(f"\n{'min_len':>8} {'mean_prec':>10} {'mean_recall':>12} "
              f"{'frac_zero':>10} {'frac_prec<0.5':>14} {'n_segments':>11}")
        for min_len in MIN_LENS:
            all_prec, all_recall = [], []
            for p, (H, ids, lookup, sim, part_of, true_spans) in cache.items():
                if not true_spans:
                    continue
                segments, n_iters, off, converged = em_segment_multi_restart(
                    H, sim, part_of, offsets=RESTART_OFFSETS, min_len=min_len, penalty=PENALTY)
                prec, rec = overlap_fracs_for_piece(segments, true_spans)
                all_prec.extend(prec)
                all_recall.extend(rec)

            if not all_prec:
                print(f"{min_len:>8}  no segments/true spans found")
                continue
            prec = np.array(all_prec)
            rec = np.array(all_recall)
            zero_frac = float((prec == 0).mean())
            poor_frac = float((prec < 0.5).mean())
            print(f"{min_len:>8} {prec.mean():>10.4f} {rec.mean():>12.4f} "
                  f"{zero_frac:>10.4f} {poor_frac:>14.4f} {len(prec):>11d}")


if __name__ == "__main__":
    main()
