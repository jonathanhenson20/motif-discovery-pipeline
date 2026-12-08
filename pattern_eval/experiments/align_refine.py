#!/usr/bin/env python3
"""
Alignment-refined extents ON TOP of the existing window/cluster pipeline.

The division of labour the rest of this project's results argue for:
  * CLUSTERING already answers "which passages are the same idea" well --
    haydn-op77n1-03 reaches ARI 1.000.
  * EXTENT is what fails -- that same piece scores Occ-F 0.000, because every
    occurrence is reported one window long.

So keep the clustering and fix only the boundaries. For each cluster, take its
member windows, expand each by PAD notes on either side, and Smith-Waterman the
note-embedding similarity submatrix between pairs of members. The aligned region
is the refined extent -- discovered from where the two occurrences actually stop
resembling each other, rather than imposed by the window grid.

This differs from urpattern_eval_concatenated.run_boundary_refinement, which
hill-climbs each boundary against its cluster CENTROID and re-embeds every
candidate span. That function was written, called once on Bach-Invention1, never
run at scale, and is scored only with ARI/pairwise/macro -- none of which can
see extent, which is the thing it exists to fix.

Baselines: ours 5-note windows Occ 0.344 (24/26) | SIATEC-BB 0.296 | VMO 0.136.
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import sys, os, json, time
import numpy as np

# (repo code folders are on sys.path via paths.add_code_paths())
import torch
from torch_geometric.data import Batch

from urpattern_eval import (
    load_model, load_piece, _note_lookup, true_patterns_for_mir_eval,
    auto_threshold, cluster_windows, pool_embedding, DEVICE,
)
from urpattern_eval_concatenated import concatenate_parts, build_graph
from local_alignment import smith_waterman
from qualifying_pieces import QUALIFYING_26
import mir_eval.pattern as mp

TISMIR     = _os.path.join(_P.PRETRAIN_SCRATCH, "4bar-2beat-rhythm-pitch-top20/epoch37-step357826-val_loss3.4517.ckpt")
TISMIR_CFG = _os.path.join(_P.PRETRAIN_SCRATCH, "4bar-2beat-rhythm-pitch-top20/config.yaml")

N_NOTES = int(os.environ.get("AR_NOTES", "5"))   # 2026-12-08: back to 5 (08-31 1-note default reverted project-wide)
PADS    = [int(x) for x in os.environ.get("AR_PADS", "3,6,10").split(",")]
GAPS    = [float(x) for x in os.environ.get("AR_GAPS", "0.1,0.3,0.6").split(",")]
PCTL    = float(os.environ.get("AR_PCTL", "90"))
MINSC   = float(os.environ.get("AR_MINSC", "1.5"))


def note_embeddings(model, piece_dict):
    """Whole-piece per-note embeddings in time order, + the note ids."""
    lookup = _note_lookup(piece_dict)
    concat, *_ = concatenate_parts(piece_dict)
    g = build_graph(concat)
    if g is None or not hasattr(g, "midi_idx"):
        return None, None, None
    with torch.no_grad():
        h = model._shared_step(Batch.from_data_list([g]).to(DEVICE), infer=True)["h"].cpu().numpy()
    rows = sorted(((lookup[int(m)][0], int(m), r) for r, m in enumerate(g.midi_idx.tolist())
                   if int(m) in lookup))
    if len(rows) < 12:
        return None, None, None
    ids = [m for _, m, _ in rows]
    H = h[[r for _, _, r in rows]]
    H = H - H.mean(axis=0, keepdims=True)
    nr = np.linalg.norm(H, axis=1, keepdims=True); nr[nr == 0] = 1.0
    return H / nr, ids, lookup


def score(ref, est):
    if not ref or not est:
        return None
    return (mp.establishment_FPR(ref, est)[0],
            mp.occurrence_FPR(ref, est)[0],
            mp.three_layer_FPR(ref, est)[0])


def main():
    pieces = sys.argv[1:] or QUALIFYING_26
    model = load_model(TISMIR, TISMIR_CFG)
    cache = {}
    for p in pieces:
        try:
            pd_ = load_piece(p)
            H, ids, lookup = note_embeddings(model, pd_)
            if H is None:
                continue
            n = len(ids)
            wins = [(s, min(s + N_NOTES, n)) for s in range(0, n - N_NOTES + 1, N_NOTES)]
            if len(wins) < 3:
                continue
            emb = np.stack([H[a:b].mean(axis=0) for a, b in wins])
            emb = emb - emb.mean(axis=0, keepdims=True)
            nr = np.linalg.norm(emb, axis=1, keepdims=True); nr[nr == 0] = 1.0
            emb = emb / nr
            labels = cluster_windows(emb @ emb.T, auto_threshold(emb @ emb.T))
            S = H @ H.T
            cache[p] = (pd_, lookup, ids, wins, list(labels), S,
                        true_patterns_for_mir_eval(pd_, p))
            print("  cached %-28s notes=%5d windows=%4d clusters=%3d"
                  % (p, n, len(wins), len(set(labels))), flush=True)
        except Exception as e:
            print("  !!! %s: %s: %s" % (p, type(e).__name__, e), flush=True)

    results = {}
    # baseline row: the unrefined windows, so the delta is visible in-run
    for pad in [None] + PADS:
        for gap in ([GAPS[0]] if pad is None else GAPS):
            key = "unrefined" if pad is None else "pad%d|gap%.1f" % (pad, gap)
            acc, npat = [], []
            t0 = time.time()
            for p, (pd_, lookup, ids, wins, labels, S, ref) in cache.items():
                try:
                    by = {}
                    for (a, b), c in zip(wins, labels):
                        by.setdefault(int(c), []).append((a, b))
                    est = []
                    for c, members in by.items():
                        if len(members) < 2:
                            continue
                        spans = []
                        if pad is None:
                            spans = list(members)
                        else:
                            n = len(ids)
                            # ONE refined span per member. Appending both sides of
                            # every pairwise alignment added ~len(members) near-
                            # duplicate copies of the reference window to the same
                            # pattern, flooding the occurrence set and sinking
                            # precision -- which is why refinement scored BELOW
                            # unrefined. The reference contributes its own span once.
                            ref_a, ref_b = members[0]
                            ref_span = [(ref_a, ref_b)]
                            for (a, b) in members[1:]:
                                A0, A1 = max(0, ref_a - pad), min(n, ref_b + pad)
                                B0, B1 = max(0, a - pad), min(n, b + pad)
                                sub = S[A0:A1, B0:B1]
                                # centre so dissimilar pairs are negative
                                # centre on a percentile, scale by a ROBUST spread.
                                # Dividing by (1 - percentile) explodes when the
                                # submatrix is uniformly similar (q -> 1): observed
                                # a [-0.49,1.0] block becoming [-19.5,1.0].
                                q = np.percentile(sub, PCTL)
                                sd = max(float(sub.std()), 1e-3)
                                sub = (sub - q) / sd
                                al = smith_waterman(sub, gap=gap, min_score=MINSC,
                                                    max_alignments=1, mask_band=0)
                                if al:
                                    x = al[0]
                                    spans.append((B0 + x["j0"], B0 + x["j1"] + 1))
                                    ref_span = [(A0 + x["i0"], A0 + x["i1"] + 1)]
                                else:
                                    spans.append((a, b))
                            spans = ref_span + spans
                            if not spans:
                                spans = list(members)
                        occs = []
                        for (a, b) in spans:
                            occ = sorted(lookup[ids[t]] for t in range(a, min(b, len(ids))))
                            if occ:
                                occs.append(occ)
                        if len(occs) >= 2:
                            est.append(occs)
                    npat.append(len(est))
                    s = score(ref, est)
                    if s:
                        acc.append(s)
                except Exception as e:
                    print("  !!! %s [%s]: %s: %s" % (p, key, type(e).__name__, e), flush=True)
            if acc:
                a = np.mean(acc, axis=0)
                nz = sum(1 for x in acc if x[1] > 0)
                results[key] = dict(est=a[0], occ=a[1], tl=a[2], nonzero=nz,
                                    n=len(acc), mean_patterns=float(np.mean(npat)))
                print("  %-16s Est=%.3f Occ=%.3f 3L=%.3f  Occ>0 %d/%d  pats=%.0f  (%.0fs)"
                      % (key, a[0], a[1], a[2], nz, len(acc), np.mean(npat),
                         time.time() - t0), flush=True)

    print("\n" + "=" * 78)
    print("ALIGNMENT-REFINED EXTENTS  (ours 5-note 0.344 | SIATEC-BB 0.296 | VMO 0.136)")
    print("=" * 78)
    print("%-18s %6s %6s %6s %8s %6s" % ("config", "Est", "Occ", "3L", "Occ>0", "pats"))
    for k in sorted(results, key=lambda x: -results[x]["occ"]):
        r = results[k]
        print("%-18s %6.3f %6.3f %6.3f  %3d/%-3d %6.0f"
              % (k, r["est"], r["occ"], r["tl"], r["nonzero"], r["n"], r["mean_patterns"]))
    out = os.path.join(os.environ.get("AR_OUT_DIR", os.getcwd()), "align_refine.json")
    json.dump(results, open(out, "w"), indent=2)
    print("\nwrote " + out)


if __name__ == "__main__":
    main()
