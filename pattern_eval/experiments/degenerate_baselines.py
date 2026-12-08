#!/usr/bin/env python3
"""
Do the Est/Occ/3L metrics reward trivial output?

Scores DEGENERATE cluster labelings through the exact same
est_occ_thr_metrics -> mir_eval.pattern path the real pipeline uses,
with the exact same windows (concatenated voice handling, 1-beat).
No model, no embeddings -- the cluster labels are assigned without ever
looking at the music, so any score here is what the METRIC hands out for
free given the segmentation alone.

Baselines:
  singleton      every window is its own pattern (max coverage, zero recurrence)
  one_cluster    all windows are one pattern with many occurrences
  random_K       random assignment into K clusters, K = #true motifs (5 seeds)
  contiguous_K   timeline cut into K equal contiguous blocks

Reference (v2 report, Table tab:clustering-algorithm, Fixed/pretrain,
26-piece avg): Est-F 0.47, Occ-F 0.12, 3L-F 0.24
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import sys, os, json, time
import numpy as np

# (repo code folders are on sys.path via paths.add_code_paths())
from urpattern_eval import (
    load_piece, load_annotations, est_occ_thr_metrics,
    make_beat_windows_meter_aware, make_windows,
)
from urpattern_eval_concatenated import (
    concatenate_parts, make_beat_windows_min_notes, PIECE_DENOMINATOR,
)
from qualifying_pieces import QUALIFYING_26

BEAT_LEN = float(os.environ.get("DEG_BEAT_LEN", "1.0"))
BAR_LEN = os.environ.get("DEG_BAR_LEN")  # if set, use bar windows instead
MIN_NOTES = 1
N_SEEDS = 5


def build_windows(piece_name):
    """Replicates run_window_level's windowing exactly, minus the model."""
    piece_dict = load_piece(piece_name)
    note_to_motif = load_annotations(piece_name)
    concat_dict, _prov, _note_prov, _shift = concatenate_parts(piece_dict)
    if BAR_LEN is not None:
        windows = make_windows(concat_dict, bar_len=int(BAR_LEN))
    else:
        denominator = PIECE_DENOMINATOR.get(piece_name, 4)
        if denominator != 4:
            windows = make_beat_windows_meter_aware(
                concat_dict, denominator=denominator, beats_per_window=BEAT_LEN,
                windower=make_beat_windows_min_notes, min_notes=MIN_NOTES)
        else:
            windows = make_beat_windows_min_notes(
                concat_dict, beat_len=BEAT_LEN, min_notes=MIN_NOTES)
    snippets = [s for _, s in windows]
    n_motifs = len(set(l for labels in note_to_motif.values() for l in labels))
    return piece_dict, snippets, max(n_motifs, 1)


def f1s(piece_dict, piece_name, snippets, labels):
    eot = est_occ_thr_metrics(piece_dict, piece_name, snippets, list(labels))
    if eot is None:
        return None
    return (eot["establishment"]["f1"], eot["occurrence"]["f1"], eot["three_layer"]["f1"])


def run_piece(piece_name):
    piece_dict, snippets, K = build_windows(piece_name)
    n = len(snippets)
    if n == 0:
        return None
    out = {"n_windows": n, "K_true_motifs": K}

    out["singleton"] = f1s(piece_dict, piece_name, snippets, range(n))
    out["one_cluster"] = f1s(piece_dict, piece_name, snippets, [0] * n)

    rnd = []
    for seed in range(N_SEEDS):
        rs = np.random.RandomState(seed)
        r = f1s(piece_dict, piece_name, snippets, rs.randint(0, K, n))
        if r:
            rnd.append(r)
    out["random_K"] = tuple(np.mean(rnd, axis=0)) if rnd else None

    block = np.minimum((np.arange(n) * K) // n, K - 1)
    out["contiguous_K"] = f1s(piece_dict, piece_name, snippets, block)
    return out


def main():
    pieces = sys.argv[1:] or QUALIFYING_26
    results = {}
    for p in pieces:
        t0 = time.time()
        try:
            r = run_piece(p)
        except Exception as e:
            print(f"  !!! FAILED {p}: {e}")
            continue
        if r is None:
            print(f"  skipped {p} (no windows)")
            continue
        results[p] = r
        print(f"\n{p}  ({r['n_windows']} windows, K={r['K_true_motifs']}, {time.time()-t0:.1f}s)")
        for k in ("singleton", "one_cluster", "random_K", "contiguous_K"):
            v = r[k]
            print(f"    {k:14s} Est={v[0]:.3f}  Occ={v[1]:.3f}  3L={v[2]:.3f}" if v
                  else f"    {k:14s} n/a")

    if len(results) > 1:
        print(f"\n{'='*62}\nMEAN over {len(results)} pieces"
              f"   (report Fixed/pretrain: Est 0.47  Occ 0.12  3L 0.24)\n{'='*62}")
        for k in ("singleton", "one_cluster", "random_K", "contiguous_K"):
            vals = [r[k] for r in results.values() if r[k]]
            if vals:
                m = np.mean(vals, axis=0)
                print(f"  {k:14s} Est={m[0]:.3f}  Occ={m[1]:.3f}  3L={m[2]:.3f}  (n={len(vals)})")

    out_path = os.path.join(os.environ.get("DEG_OUT_DIR", os.getcwd()),
                            "degenerate_baselines_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
