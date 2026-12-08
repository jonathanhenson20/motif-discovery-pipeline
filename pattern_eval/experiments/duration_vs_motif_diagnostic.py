#!/usr/bin/env python3
"""
The "concrete way" to test Prof. Temperley's finding (2026-09-03 email):
that note-level clusters seem to track RHYTHM/DURATION class rather than
real motivic content (e.g. "the model simply labels all 16th notes as
motif 2, and all 8th-notes and longer notes as motif 1").

This checks whether that's already true of the RAW EMBEDDING SIMILARITY
MATRIX, before any clustering or DP touches it -- if duration explains most
of the similarity structure, the problem lives upstream in the backbone /
contrastive objective, and no amount of downstream segmentation cleverness
will fix it. If similarity tracks true motif membership much better than it
tracks duration, the problem is more likely in the clustering/DP layer.

Method: whole-piece encode -> per-note embeddings (same validated pattern as
note_similarity()/note_embeddings() elsewhere). For every pair of notes with
a true motif label, compute cosine similarity, and split pairs into 4 groups:
  same duration, same motif      (expect HIGH if healthy)
  same duration, different motif (expect LOW if healthy; HIGH = duration leak)
  different duration, same motif (expect HIGH if healthy -- this is the
                                   hard case: recognizing a motif despite a
                                   rhythmic variation)
  different duration, different motif (expect LOW)
Report mean similarity per group, plus point-biserial correlations of
similarity against "same duration" and against "same motif" as two separate
binary predictors, to see which one similarity actually tracks.
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import sys, os, itertools
import numpy as np

EVAL_ROOT = _P.EVAL_ROOT  # dataset/, checkpoints/, moemb/ -- see paths.py
# (repo code folders are on sys.path via paths.add_code_paths())
# (repo code folders are on sys.path via paths.add_code_paths())
import torch
torch.set_num_threads(int(os.environ.get("DVM_NUM_THREADS", "1")))

from urpattern_eval import load_model, load_piece, load_annotations
from dp_boundary_discovery import note_embeddings as _dp_note_embeddings, _KNOWN as DP_KNOWN
from qualifying_pieces import QUALIFYING_26

# Reuses dp_boundary_discovery's own checkpoint registry (tismir/v24/v25/...)
# rather than duplicating paths here -- same convention as dp_debug_one_piece.py,
# so the local-bundle copy of this file needs no path edits.
CKPTS = [(n, *DP_KNOWN[n]) for n in os.environ.get("DVM_CKPTS", "tismir").split(",")]

MAX_PAIRS = int(os.environ.get("DVM_MAX_PAIRS", "200000"))  # subsample if a piece has more note-pairs than this


def note_embeddings_with_dur(model, piece_dict):
    """Whole-piece per-note embeddings + duration + true motif label, all
    aligned to the same note order. Delegates the actual encode/sort/
    normalize to dp_boundary_discovery.note_embeddings() -- the validated,
    bug-fixed (concatenated-timeline sort, not true-onset sort) pattern --
    rather than re-deriving it, so this diagnostic sees exactly the same
    embeddings the DP itself operates on. Duration comes directly from the
    piece_dict's own note dicts (not the graph), keyed by midi_idx same as
    _note_lookup."""
    H, ids, lookup, part_of = _dp_note_embeddings(model, piece_dict)
    if H is None:
        return None, None, None, None

    dur_lookup = {}
    for m in piece_dict["measures"]:
        for n in m["notes"]:
            dur_lookup[n["midi_idx"]] = float(n.get("dur", 1.0))
    durs = np.array([dur_lookup.get(m, -1.0) for m in ids])
    return H, ids, durs, lookup


def main():
    pieces = sys.argv[1:] or QUALIFYING_26
    for ck_name, ck, ck_cfg in CKPTS:
        print(f"\n{'#'*72}\n# {ck_name}\n{'#'*72}", flush=True)
        model = load_model(ck, ck_cfg)

        all_sim, all_same_dur, all_same_motif = [], [], []
        group_sums = {(sd, sm): [0.0, 0] for sd in (0, 1) for sm in (0, 1)}

        for p in pieces:
            try:
                piece_dict = load_piece(p)
                H, ids, durs, lookup = note_embeddings_with_dur(model, piece_dict)
                if H is None:
                    continue
                note_to_motif = load_annotations(p)
                labels = [note_to_motif.get(mid, [None])[0] for mid in ids]

                labeled = [t for t in range(len(ids)) if labels[t] is not None]
                if len(labeled) < 4:
                    continue

                pairs = list(itertools.combinations(labeled, 2))
                if len(pairs) > MAX_PAIRS:
                    rng = np.random.default_rng(42)
                    idx = rng.choice(len(pairs), MAX_PAIRS, replace=False)
                    pairs = [pairs[i] for i in idx]

                sim = H @ H.T
                for (i, j) in pairs:
                    s = float(sim[i, j])
                    same_dur = int(abs(durs[i] - durs[j]) < 1e-6)
                    same_motif = int(labels[i] == labels[j])
                    all_sim.append(s)
                    all_same_dur.append(same_dur)
                    all_same_motif.append(same_motif)
                    key = (same_dur, same_motif)
                    group_sums[key][0] += s
                    group_sums[key][1] += 1
                print(f"    {p}: {len(pairs)} labeled note-pairs", flush=True)
            except Exception as e:
                print(f"    !!! {p}: {type(e).__name__}: {e}", flush=True)

        if not all_sim:
            print("  no labeled pairs found"); continue

        all_sim = np.array(all_sim)
        all_same_dur = np.array(all_same_dur)
        all_same_motif = np.array(all_same_motif)

        def point_biserial(x_binary, y_cont):
            g1, g0 = y_cont[x_binary == 1], y_cont[x_binary == 0]
            if len(g1) < 2 or len(g0) < 2:
                return float("nan")
            return float(np.corrcoef(x_binary, y_cont)[0, 1])

        r_dur = point_biserial(all_same_dur, all_sim)
        r_motif = point_biserial(all_same_motif, all_sim)

        print(f"\n{'='*78}\n{ck_name}: does similarity track DURATION or true MOTIF membership?\n{'='*78}")
        print(f"total labeled pairs: {len(all_sim)}\n")
        print(f"{'same_dur':>9} {'same_motif':>11} {'mean_sim':>9} {'n_pairs':>9}")
        for sd in (0, 1):
            for sm in (0, 1):
                s, n = group_sums[(sd, sm)]
                mean_s = s / n if n else float("nan")
                print(f"{sd:9d} {sm:11d} {mean_s:9.4f} {n:9d}")

        print(f"\npoint-biserial correlation, similarity vs same-DURATION:  r={r_dur:+.4f}")
        print(f"point-biserial correlation, similarity vs same-MOTIF:     r={r_motif:+.4f}")
        verdict = ("similarity tracks DURATION more than true motif -- consistent with "
                   "Temperley's finding (rhythm-class leak)" if r_dur > r_motif else
                   "similarity tracks true MOTIF membership more than duration -- the "
                   "embedding space itself looks OK; the problem is more likely downstream "
                   "in clustering/segmentation")
        print(f"\nVERDICT: {verdict}")


if __name__ == "__main__":
    main()
