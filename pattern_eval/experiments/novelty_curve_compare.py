#!/usr/bin/env python3
"""
NOVELTY-CURVE segmentation (Foote, "Automatic Audio Segmentation Using a
Measure of Audio Novelty", ICME 2000), scored with REAL mir_eval.pattern
(Est/Occ/3L) for the first time -- urpattern_novelty_segment.py (the
existing implementation) has never been scored on anything but IoU/IOU-based
score_against_truth, so it's never been directly comparable to the rest of
this project's baseline table (Occ-F is the only trustworthy metric here).

Design: reuses diagonal_extract.py's substrate (whole-piece encode -> time-
ordered per-note embeddings -> centred cosine similarity matrix) rather than
urpattern_novelty_segment.py's older per-beat-window pipeline (make_beat_windows
+ get_embedding), since that substrate is already validated against the
CURRENT tismir/v24-v27 checkpoints. Applies Foote's checkerboard-kernel
novelty function along the note x note similarity matrix's diagonal (same
math as urpattern_novelty_segment.py's checkerboard_kernel/novelty_curve,
imported directly, unmodified) to get NOTE-LEVEL boundaries -- a clean,
non-overlapping partition of the whole piece into candidate segments -- then
embeds+clusters those segments (same Otsu-threshold + average-linkage
pipeline as everywhere else) and scores the resulting pattern groups against
ground truth via mir_eval.pattern, exactly like diagonal_extract.py and
local_alignment_compare.py do.

Numbers to beat (26-piece qualifying set):
  ours, 5-note fixed windows   Est 0.776 / Occ 0.344 / 3L 0.354, 24/26
  diagonal tracing, best (v27) Est ~0.47 / Occ 0.271 / 3L 0.133, 23/26
  VMO                          Est 0.510 / Occ 0.136 / 3L 0.133, 21/26
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import sys, os, json, time
from collections import defaultdict
import numpy as np
from scipy.signal import find_peaks

# (repo code folders are on sys.path via paths.add_code_paths())
import torch
# PyTorch's CPU default (one thread per core) causes catastrophic
# thread-synchronization overhead for workloads this small (whole-piece
# graphs, a few hundred notes) -- measured 2650x slowdown for the
# PatternGraph training pipeline at the default vs 1 thread on a 64-core
# machine (see train_contrastive.py). Same fix applies here.
torch.set_num_threads(int(os.environ.get("NOV_NUM_THREADS", "1")))
from torch_geometric.data import Batch

from urpattern_eval import (
    load_model, load_piece, _note_lookup, true_patterns_for_mir_eval,
    auto_threshold, cluster_windows, DEVICE,
)
from urpattern_eval_concatenated import concatenate_parts, build_graph
from urpattern_novelty_segment import checkerboard_kernel, novelty_curve
from qualifying_pieces import QUALIFYING_26
import mir_eval.pattern as mp

TISMIR     = _os.path.join(_P.PRETRAIN_SCRATCH, "4bar-2beat-rhythm-pitch-top20/epoch37-step357826-val_loss3.4517.ckpt")
TISMIR_CFG = _os.path.join(_P.PRETRAIN_SCRATCH, "4bar-2beat-rhythm-pitch-top20/config.yaml")
V24 = _P.run_path("40songs_1bar_v24_tismir_cpu/backbone_finetuned.ckpt")
V25 = _P.run_path("40songs_1bar_v25_noteloss_cpu/backbone_finetuned.ckpt")
V26 = _P.run_path("v26/backbone_finetuned.ckpt")
V27 = _P.run_path("v27/backbone_finetuned.ckpt")
_KNOWN = {
    "tismir": (TISMIR, TISMIR_CFG),
    "v24":    (V24, TISMIR_CFG),
    "v25":    (V25, TISMIR_CFG),
    "v26":    (V26, TISMIR_CFG),
    "v27":    (V27, TISMIR_CFG),
}
CKPTS = [(n, *_KNOWN[n]) for n in os.environ.get("NOV_CKPTS", "tismir,v24,v25,v26,v27").split(",")]

# checkerboard kernel half-width, in NOTES (not beats -- this substrate is
# note-level, unlike urpattern_novelty_segment.py's per-beat-window version)
KERNEL_HALF_WIDTHS = [int(x) for x in os.environ.get("NOV_KERNEL_HW", "2,4,8").split(",")]
MIN_PROMINENCES    = [float(x) for x in os.environ.get("NOV_MIN_PROM", "0.10,0.15,0.25").split(",")]
MIN_DISTANCE_NOTES = [int(x) for x in os.environ.get("NOV_MIN_DIST", "3,5").split(",")]
MIN_RECURRENCE     = int(os.environ.get("NOV_MIN_RECUR", "2"))


def note_similarity(model, concat_dict, lookup):
    """Whole-piece encode -> per-note embeddings in TIME order -> centred
    cosine similarity. Identical substrate to diagonal_extract.py's function
    of the same name (kept independent rather than imported, so a future
    edit to one doesn't silently change the other's already-validated
    behavior) -- see that file for the full rationale."""
    data = build_graph(concat_dict)
    if data is None or not hasattr(data, "midi_idx") or data.midi_idx is None:
        return None, None
    batch = Batch.from_data_list([data]).to(DEVICE)
    with torch.no_grad():
        h = model._shared_step(batch, infer=True)["h"].cpu().numpy()
    midi_idx = data.midi_idx.tolist()

    keep = [(lookup[m][0], m, r) for r, m in enumerate(midi_idx) if m in lookup]
    if len(keep) < 8:
        return None, None
    keep.sort()
    rows = [r for _, _, r in keep]
    ordered_midi = [m for _, m, _ in keep]

    h = h[rows]
    h = h - h.mean(axis=0, keepdims=True)
    n = np.linalg.norm(h, axis=1, keepdims=True); n[n == 0] = 1.0
    h = h / n
    return ordered_midi, h @ h.T


def segments_from_curve(n, curve, min_prominence, min_distance):
    """1D novelty curve -> NOTE-INDEX breakpoints -> consecutive
    (i0, i1) spans covering the whole sequence, non-overlapping by
    construction. Always includes 0 and n as boundaries."""
    peaks, _ = find_peaks(curve, prominence=min_prominence, distance=max(1, min_distance))
    boundaries = sorted(set([0] + [int(p) for p in peaks] + [n]))
    return [(boundaries[i], boundaries[i + 1]) for i in range(len(boundaries) - 1)
            if boundaries[i + 1] > boundaries[i]]


def cluster_and_group(segments, sim, ordered_midi, lookup, min_recurrence=2):
    """Mean-pool each segment's per-note similarity-space rows (proxy for
    embedding without re-touching the backbone), cluster via the same
    Otsu-threshold pipeline as everywhere else, group same-cluster segments
    into mir_eval.pattern-format patterns (list of occurrences, each a list
    of (onset, midi) tuples). Filters to clusters with >= min_recurrence
    distinct segments -- a pattern that "recurs" once isn't a pattern."""
    if len(segments) < 2:
        return []
    seg_vecs = np.array([sim[i0:i1].mean(axis=0) for i0, i1 in segments])
    centered = seg_vecs - seg_vecs.mean(axis=0, keepdims=True)
    nrm = np.linalg.norm(centered, axis=1, keepdims=True); nrm[nrm == 0] = 1.0
    centered = centered / nrm
    seg_sim = centered @ centered.T
    threshold = auto_threshold(seg_sim)
    labels = cluster_windows(seg_sim, threshold)

    by_cluster = defaultdict(list)
    for (i0, i1), c in zip(segments, labels):
        by_cluster[c].append((i0, i1))

    patterns = []
    for c, spans in by_cluster.items():
        if len(spans) < min_recurrence:
            continue
        occs = []
        for i0, i1 in spans:
            occ = sorted(lookup[ordered_midi[t]] for t in range(i0, i1) if ordered_midi[t] in lookup)
            if occ:
                occs.append(occ)
        if len(occs) >= min_recurrence:
            patterns.append(occs)
    return patterns


def score(ref, est):
    if not ref or not est:
        return None
    return (mp.establishment_FPR(ref, est)[0],
            mp.occurrence_FPR(ref, est)[0],
            mp.three_layer_FPR(ref, est)[0])


def main():
    pieces = sys.argv[1:] or QUALIFYING_26
    results = {}
    for ck_name, ck, ck_cfg in CKPTS:
        print(f"\n{'#'*72}\n# {ck_name}\n{'#'*72}", flush=True)
        model = load_model(ck, ck_cfg)
        cache = {}
        for p in pieces:
            try:
                piece_dict = load_piece(p)
                lookup = _note_lookup(piece_dict)
                concat_dict, *_ = concatenate_parts(piece_dict)
                ordered_midi, sim = note_similarity(model, concat_dict, lookup)
                if sim is None:
                    print(f"    skip {p}: no usable graph", flush=True); continue
                cache[p] = (piece_dict, lookup, ordered_midi, sim,
                            true_patterns_for_mir_eval(piece_dict, p))
            except Exception as e:
                print(f"    !!! {p}: {type(e).__name__}: {e}", flush=True)
        del model

        for kw in KERNEL_HALF_WIDTHS:
            for prom in MIN_PROMINENCES:
                for dist in MIN_DISTANCE_NOTES:
                    key = f"{ck_name}|kw{kw}|prom{prom}|dist{dist}"
                    acc, npat, nseg = [], [], []
                    t0 = time.time()
                    for p, (piece_dict, lookup, ordered_midi, sim, ref) in cache.items():
                        try:
                            curve = novelty_curve(sim, kw)
                            segs = segments_from_curve(len(ordered_midi), curve, prom, dist)
                            nseg.append(len(segs))
                            est = cluster_and_group(segs, sim, ordered_midi, lookup,
                                                    min_recurrence=MIN_RECURRENCE)
                            npat.append(len(est))
                            s = score(ref, est)
                            if s:
                                acc.append(s)
                        except Exception as e:
                            print(f"    !!! {p} [{key}]: {type(e).__name__}: {e}", flush=True)
                    if acc:
                        a = np.mean(acc, axis=0)
                        nz = sum(1 for x in acc if x[1] > 0)
                        results[key] = dict(est=a[0], occ=a[1], tl=a[2], nonzero=nz,
                                            n=len(acc), mean_patterns=float(np.mean(npat)),
                                            mean_segments=float(np.mean(nseg)))
                        print(f"  {key:26s} Est={a[0]:.3f} Occ={a[1]:.3f} 3L={a[2]:.3f}"
                              f"  Occ>0 {nz}/{len(acc)}  segs/piece={np.mean(nseg):.0f}"
                              f"  pats/piece={np.mean(npat):.0f}  ({time.time()-t0:.0f}s)", flush=True)

    print(f"\n{'='*90}\nSUMMARY  (fixed 5-note: Est 0.776 Occ 0.344 | diag best (v27) Occ 0.271 | VMO 0.136)\n{'='*90}")
    print(f"{'config':26s} {'Est':>6} {'Occ':>6} {'3L':>6} {'Occ>0':>7} {'segs':>6} {'pats':>6}")
    for k in sorted(results, key=lambda x: -results[x]["occ"])[:30]:
        r = results[k]
        print(f"{k:26s} {r['est']:6.3f} {r['occ']:6.3f} {r['tl']:6.3f}"
              f"  {r['nonzero']:3d}/{r['n']:-3d} {r['mean_segments']:6.0f} {r['mean_patterns']:6.0f}")

    out = os.path.join(os.environ.get("NOV_OUT_DIR", os.getcwd()), "novelty_curve_compare.json")
    json.dump(results, open(out, "w"), indent=2)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
