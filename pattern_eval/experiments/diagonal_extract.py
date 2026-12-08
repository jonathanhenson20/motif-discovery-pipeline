#!/usr/bin/env python3
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import os
EVAL_ROOT = _P.EVAL_ROOT  # dataset/, checkpoints/, moemb/ -- see paths.py
"""
STAGE A: discover motifs by tracing diagonals in the note x note similarity
matrix, so an occurrence's EXTENT is found rather than imposed by a window.

No training and no new model -- this reuses the existing pretrained encoder and
the whole-piece note-level similarity matrix that _note_level_core already
builds. The only change is what happens on top of that matrix: instead of
CLUSTERING notes (which groups notes that sound alike, saying nothing about
repeated sequences), we trace diagonal runs, which is what a repeated passage
actually looks like in a self-similarity matrix.

    a run along sim[i, i+d] from i0..i1  <=>  notes i0..i1 recur at i0+d..i1+d

Both endpoints of that run are discovered, so the resulting occurrence has a
real extent. Runs are then linked transitively: if span X pairs with Y and Y
pairs with Z, all three are occurrences of one pattern.

The point of Stage A is to find out whether the CURRENT embeddings already
support alignment-based extraction, before spending anything on the note-level
training objective (Stage B). Baseline to beat: Occ-F 0.344 at 5-note /1-bar
fixed windows, 24/26 pieces non-zero.
"""
import sys, os, json, time
from collections import defaultdict
import numpy as np

# (repo code folders are on sys.path via paths.add_code_paths())
import torch
from torch_geometric.data import Batch

from urpattern_eval import (
    load_model, load_piece, load_annotations, _note_lookup,
    true_patterns_for_mir_eval, DEVICE,
)
from urpattern_eval_concatenated import concatenate_parts, build_graph
from qualifying_pieces import QUALIFYING_26
import mir_eval.pattern as mp

PRETRAIN = _os.path.join(_P.PRETRAIN_HOME, "graph_edge_pretrain_dpitch_fixed/epoch27-step73927-val_loss2.5640.ckpt")
V19      = _P.run_path("40songs_1bar_v19/backbone_finetuned.ckpt")
CFG      = _os.path.join(_P.PRETRAIN_HOME, "graph_edge_pretrain_dpitch_fixed/config.yaml")
TISMIR     = os.path.join(EVAL_ROOT, "checkpoints/tismir/epoch37-step357826-val_loss3.4517.ckpt")
TISMIR_CFG = os.path.join(EVAL_ROOT, "checkpoints/tismir/config.yaml")

# Default is the current backbone. "pretrain"/"v19" are the pre-ismir2026 era and
# will NOT load while RAModel is on that branch -- kept only for the record.
V24 = os.path.join(EVAL_ROOT, "checkpoints/v24/backbone_finetuned.ckpt")
V25 = os.path.join(EVAL_ROOT, "checkpoints/v25/backbone_finetuned.ckpt")
V26 = os.path.join(EVAL_ROOT, "checkpoints/v26/backbone_finetuned.ckpt")  # note-count windows (3-7 notes), new augmentation pool
V27 = os.path.join(EVAL_ROOT, "checkpoints/v27/backbone_finetuned.ckpt")  # 1-bar windows (v25 recipe), new augmentation pool
V28 = os.path.join(EVAL_ROOT, "checkpoints/v28/backbone_finetuned.ckpt")  # variable TIME-span windows (1 beat .. 2 bars), new augmentation pool
_KNOWN = {
    "pretrain": (PRETRAIN, CFG),
    "v19":      (V19, CFG),
    "tismir":   (TISMIR, TISMIR_CFG),   # tismir backbone, no CL
    "v24":      (V24, TISMIR_CFG),      # tismir + window-level CL (control)
    "v25":      (V25, TISMIR_CFG),      # tismir + window CL + note-correspondence loss (Stage B)
    "v26":      (V26, TISMIR_CFG),      # note-unit windows + new augmentation pool
    "v27":      (V27, TISMIR_CFG),      # 1-bar windows + new augmentation pool (vs v25)
    "v28":      (V28, TISMIR_CFG),      # variable time-span windows (1 beat .. 2 bars) + new augmentation pool
}
CKPTS = [(n, *_KNOWN[n]) for n in os.environ.get("DIAG_CKPTS", "tismir").split(",")]

# parameter grid -- (percentile for the similarity threshold, min run length in notes)
PCTLS    = [float(x) for x in os.environ.get("DIAG_PCTLS", "97,99,99.5").split(",")]
MIN_LENS = [int(x)   for x in os.environ.get("DIAG_MIN_LENS", "3,5,8").split(",")]
SMOOTH   = int(os.environ.get("DIAG_SMOOTH", "3"))    # moving average along each diagonal
GAP      = int(os.environ.get("DIAG_GAP", "1"))       # cells below threshold tolerated inside a run
OVERLAP  = float(os.environ.get("DIAG_OVERLAP", "0.7"))  # Jaccard for "same span"


def note_similarity(model, concat_dict, lookup):
    """Whole-piece encode -> per-note embeddings in TIME order -> centred cosine."""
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
    keep.sort()                                   # time order is what a diagonal means
    rows = [r for _, _, r in keep]
    ordered_midi = [m for _, m, _ in keep]

    h = h[rows]
    h = h - h.mean(axis=0, keepdims=True)
    n = np.linalg.norm(h, axis=1, keepdims=True); n[n == 0] = 1.0
    h = h / n
    return ordered_midi, h @ h.T


def _smooth(v, k):
    if k <= 1 or len(v) < k:
        return v
    return np.convolve(v, np.ones(k) / k, mode="same")


def trace_diagonals(sim, pctl, min_len):
    """-> list of (i0, i1, j0, j1) note-index spans; run i0..i1 recurs at j0..j1."""
    N = sim.shape[0]
    off = sim[np.triu_indices(N, k=1)]
    if off.size == 0:
        return []
    thr = np.percentile(off, pctl)

    runs = []
    for d in range(min_len, N):                   # lag: how far apart the two copies are
        diag = _smooth(np.diagonal(sim, offset=d), SMOOTH)
        above = diag >= thr
        i = 0
        L = len(above)
        while i < L:
            if not above[i]:
                i += 1
                continue
            j = i
            gaps = 0
            k = i + 1
            while k < L:
                if above[k]:
                    j = k
                    gaps = 0
                elif gaps < GAP:
                    gaps += 1
                else:
                    break
                k += 1
            if j - i + 1 >= min_len:
                runs.append((i, j, i + d, j + d))
            i = max(k, i + 1)
    return runs


def group_patterns(runs, ordered_midi, lookup, overlap=OVERLAP):
    """Link spans transitively into patterns. Two spans are the same occurrence
    when their note ranges overlap by >= `overlap` (Jaccard)."""
    spans = []
    def canon(a, b):
        for idx, (x, y) in enumerate(spans):
            inter = min(b, y) - max(a, x) + 1
            if inter > 0:
                union = max(b, y) - min(a, x) + 1
                if inter / union >= overlap:
                    return idx
        spans.append((a, b))
        return len(spans) - 1

    parent = {}
    def find(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x]); x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        parent.setdefault(ra, ra); parent.setdefault(rb, rb)
        if ra != rb:
            parent[ra] = rb

    for i0, i1, j0, j1 in runs:
        a, b = canon(i0, i1), canon(j0, j1)
        parent.setdefault(a, a); parent.setdefault(b, b)
        union(a, b)

    comps = defaultdict(list)
    for idx in range(len(spans)):
        comps[find(idx)].append(idx)

    patterns = []
    for members in comps.values():
        if len(members) < 2:                      # a pattern must actually recur
            continue
        occs = []
        for m in members:
            a, b = spans[m]
            occ = sorted(lookup[ordered_midi[t]] for t in range(a, b + 1)
                         if ordered_midi[t] in lookup)
            if occ:
                occs.append(occ)
        if len(occs) >= 2:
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
        for p in pieces:                          # encode once per piece, reuse per config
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

        for pctl in PCTLS:
            for min_len in MIN_LENS:
                key = f"{ck_name}|pctl{pctl}|min{min_len}"
                acc, npat = [], []
                t0 = time.time()
                for p, (piece_dict, lookup, ordered_midi, sim, ref) in cache.items():
                    try:
                        runs = trace_diagonals(sim, pctl, min_len)
                        est = group_patterns(runs, ordered_midi, lookup)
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
                                        n=len(acc), mean_patterns=float(np.mean(npat)))
                    print(f"  {key:28s} Est={a[0]:.3f} Occ={a[1]:.3f} 3L={a[2]:.3f}"
                          f"  Occ>0 {nz}/{len(acc)}  pats/piece={np.mean(npat):.0f}"
                          f"  ({time.time()-t0:.0f}s)", flush=True)
        del model

    print(f"\n{'='*84}\nSUMMARY   (fixed-window baseline: 5note/1bar per_window Est 0.776 Occ 0.344, 24/26)\n{'='*84}")
    print(f"{'config':30s} {'Est':>6} {'Occ':>6} {'3L':>6} {'Occ>0':>7} {'pats':>6}")
    for k in sorted(results, key=lambda x: -results[x]["occ"]):
        r = results[k]
        print(f"{k:30s} {r['est']:6.3f} {r['occ']:6.3f} {r['tl']:6.3f}"
              f"  {r['nonzero']:3d}/{r['n']:-3d} {r['mean_patterns']:6.0f}")

    out = os.path.join(os.environ.get("DIAG_OUT_DIR", os.getcwd()), "diagonal_extract.json")
    json.dump(results, open(out, "w"), indent=2)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
