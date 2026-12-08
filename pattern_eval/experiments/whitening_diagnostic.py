#!/usr/bin/env python3
"""
Zero-retrain test: does POST-HOC WHITENING of the embedding space reduce the
duration/pitch-register leak that duration_vs_motif_diagnostic.py and
segment_stat_diagnostic.py found?

This is diagonal whitening (per-dimension standardization: subtract the
GLOBAL per-dimension mean across every note in every piece, divide by the
GLOBAL per-dimension std), NOT full PCA/ZCA covariance whitening -- simpler,
cheaper, and the natural first thing to try. If some embedding dimensions
have collapsed to near-constant values (low variance) while others carry
most of the "useful" spread, standardizing gives every dimension equal
weight in the cosine similarity that everything downstream (clustering, DP,
retrieval) is computed from -- purely a post-processing step, no retraining,
no change to the checkpoint.

note_embeddings() in dp_boundary_discovery.py already mean-centers PER PIECE
before L2-normalizing -- this is a GLOBAL (pooled across all 26 pieces)
per-dimension mean/std instead, since a dimension that's collapsed dataset-
wide wouldn't necessarily show up as collapsed within any single piece's own
mean-centering.

Two-pass: pass 1 encodes every piece once and caches (H_raw, ids, lookup,
part_of, piece_dict) for all of them, plus pools every row to fit the global
per-dimension mean/std; pass 2 re-runs segment_stat_diagnostic's exact
occurrence-pair correlation analysis TWICE per checkpoint -- once on the raw
(already per-piece-centered + L2-normalized) embeddings, once on the same
embeddings after global standardization + re-normalization -- so the two
numbers are directly comparable side by side.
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
torch.set_num_threads(int(os.environ.get("WD_NUM_THREADS", "1")))

from urpattern_eval import load_model, load_piece, load_annotation_occurrences
from dp_boundary_discovery import note_embeddings as _dp_note_embeddings, _KNOWN as DP_KNOWN
from qualifying_pieces import QUALIFYING_26

CKPTS = [(n, *DP_KNOWN[n]) for n in os.environ.get("WD_CKPTS", "v27").split(",")]
MIN_OCC_NOTES = int(os.environ.get("WD_MIN_OCC_NOTES", "2"))
MAX_PAIRS = int(os.environ.get("WD_MAX_PAIRS", "200000"))


def _renormalize(H):
    nr = np.linalg.norm(H, axis=1, keepdims=True)
    nr[nr == 0] = 1.0
    return H / nr


def occurrence_stats_from_H(H, ids, lookup, piece_dict, piece_name):
    """Same occurrence-building logic as segment_stat_diagnostic.py's
    occurrence_stats(), but takes an already-computed H (so it can be called
    twice per piece -- once raw, once whitened -- without re-encoding)."""
    id_to_row = {m: r for r, m in enumerate(ids)}
    dur_lookup = {}
    for m in piece_dict["measures"]:
        for n in m["notes"]:
            dur_lookup[n["midi_idx"]] = float(n.get("dur", 1.0))

    occs = []
    for label, midi_ids in load_annotation_occurrences(piece_name):
        rows = [id_to_row[m] for m in midi_ids if m in id_to_row]
        present = [m for m in midi_ids if m in id_to_row]
        if len(rows) < MIN_OCC_NOTES:
            continue
        onsets = sorted(lookup[m][0] for m in present)
        span = onsets[-1] - onsets[0]
        if span <= 0:
            continue
        emb = H[rows].mean(axis=0)
        nrm = np.linalg.norm(emb)
        if nrm == 0:
            continue
        emb = emb / nrm
        durs = [dur_lookup.get(m, 1.0) for m in present]
        pitches = [lookup[m][1] for m in present]
        occs.append({
            "label": label, "emb": emb, "n_notes": len(present),
            "note_density": len(present) / span,
            "dur_mean": float(np.mean(durs)),
            "pitch_mean": float(np.mean(pitches)),
        })
    return occs


def point_biserial_or_pearson(x, y):
    if len(set(np.round(x, 6))) < 2:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def run_analysis(all_occs_per_piece):
    sims, same_motif, d_nnotes, d_density, d_durmean, d_pitchmean = [], [], [], [], [], []
    for occs in all_occs_per_piece:
        if len(occs) < 3:
            continue
        pairs = list(itertools.combinations(range(len(occs)), 2))
        if len(pairs) > MAX_PAIRS:
            rng = np.random.default_rng(42)
            sel = rng.choice(len(pairs), MAX_PAIRS, replace=False)
            pairs = [pairs[i] for i in sel]
        for i, j in pairs:
            a, b = occs[i], occs[j]
            sims.append(float(a["emb"] @ b["emb"]))
            same_motif.append(int(a["label"] == b["label"]))
            d_nnotes.append(-abs(a["n_notes"] - b["n_notes"]))
            d_density.append(-abs(a["note_density"] - b["note_density"]))
            d_durmean.append(-abs(a["dur_mean"] - b["dur_mean"]))
            d_pitchmean.append(-abs(a["pitch_mean"] - b["pitch_mean"]))
    if not sims:
        return None
    sims = np.array(sims)
    return {
        "n_pairs": len(sims),
        "sim_mean": float(sims.mean()), "sim_std": float(sims.std()),
        "same_motif": point_biserial_or_pearson(np.array(same_motif), sims),
        "d_n_notes": point_biserial_or_pearson(np.array(d_nnotes), sims),
        "d_note_density": point_biserial_or_pearson(np.array(d_density), sims),
        "d_dur_mean": point_biserial_or_pearson(np.array(d_durmean), sims),
        "d_pitch_mean": point_biserial_or_pearson(np.array(d_pitchmean), sims),
    }


def print_result(title, res):
    print(f"\n--- {title} ---")
    if res is None:
        print("  no usable occurrence pairs"); return
    print(f"n_pairs={res['n_pairs']}  sim_mean={res['sim_mean']:+.4f}  sim_std={res['sim_std']:.4f}")
    order = [("same_motif (TRUE SIGNAL)", "same_motif"), ("-|d dur_mean|", "d_dur_mean"),
             ("-|d note_density|", "d_note_density"), ("-|d pitch_mean|", "d_pitch_mean"),
             ("-|d n_notes|", "d_n_notes")]
    ranked = sorted(order, key=lambda kv: -abs(res[kv[1]]))
    for name, key in ranked:
        print(f"  r = {res[key]:+.4f}   {name}")


def main():
    pieces = sys.argv[1:] or QUALIFYING_26
    for ck_name, ck, ck_cfg in CKPTS:
        print(f"\n{'#'*72}\n# {ck_name}\n{'#'*72}", flush=True)
        model = load_model(ck, ck_cfg)

        # ---- pass 1: encode every piece once, pool all rows for global stats ----
        cache = []  # (piece_name, H, ids, lookup, piece_dict)
        all_rows = []
        for p in pieces:
            try:
                piece_dict = load_piece(p)
                H, ids, lookup, part_of = _dp_note_embeddings(model, piece_dict)
                if H is None:
                    continue
                cache.append((p, H, ids, lookup, piece_dict))
                all_rows.append(H)
                print(f"    encoded {p}: {len(ids)} notes", flush=True)
            except Exception as e:
                print(f"    !!! {p}: {type(e).__name__}: {e}", flush=True)

        if not cache:
            print("  no usable pieces"); continue

        pooled = np.concatenate(all_rows, axis=0)
        g_mean = pooled.mean(axis=0)
        g_std = pooled.std(axis=0)
        g_std_safe = np.where(g_std < 1e-8, 1.0, g_std)
        collapsed = int((g_std < 1e-4).sum())
        print(f"\n  global per-dim std: min={g_std.min():.5f} max={g_std.max():.5f} "
              f"median={np.median(g_std):.5f}  ({collapsed}/{len(g_std)} dims ~collapsed, std<1e-4)")

        # ---- pass 2: build occurrence stats twice per piece (raw vs whitened) ----
        occs_raw, occs_white = [], []
        for p, H, ids, lookup, piece_dict in cache:
            occs_raw.append(occurrence_stats_from_H(H, ids, lookup, piece_dict, p))
            H_white = _renormalize((H - g_mean) / g_std_safe)
            occs_white.append(occurrence_stats_from_H(H_white, ids, lookup, piece_dict, p))

        res_raw = run_analysis(occs_raw)
        res_white = run_analysis(occs_white)
        print(f"\n{'='*78}\n{ck_name}: raw vs. globally-whitened embeddings\n{'='*78}")
        print_result("RAW (per-piece centered + L2-normalized, as used everywhere else)", res_raw)
        print_result("WHITENED (+ global per-dim standardization)", res_white)

        if res_raw and res_white:
            raw_ratio = abs(res_raw["d_dur_mean"]) / max(abs(res_raw["same_motif"]), 1e-9)
            white_ratio = abs(res_white["d_dur_mean"]) / max(abs(res_white["same_motif"]), 1e-9)
            print(f"\ndur_mean/motif ratio:  raw={raw_ratio:.3f}   whitened={white_ratio:.3f}")
            verdict = ("whitening measurably shrinks the shortcut's dominance"
                       if white_ratio < raw_ratio * 0.9 else
                       "whitening does NOT meaningfully change the shortcut's dominance")
            print(f"VERDICT: {verdict}")


if __name__ == "__main__":
    main()
