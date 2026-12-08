#!/usr/bin/env python3
"""
MoEmb's OWN discovery method (find_motives_sim, reimplemented as
baseline_moemb.py's their_discovery()) applied to OUR OWN PatternGraph
embeddings -- completes the 2x2 grid (representation x discovery method)
implicit in the MoEmb comparison:

                    our discovery      their discovery
  MoEmb embeddings   Occ 0.099          Occ 0.163
  PatternGraph        Occ 0.344 (hdln)   <-- this script

PatternGraph has no MNID/boundary classifier of its own (that's a MoEmb-
specific supervised component), so there's no real onset/offset-flagged
subset of notes to restrict candidate generation to. Rather than bolt on a
separate boundary detector (which would conflate "is their clustering
better" with "is that boundary detector good"), this treats EVERY note as
both a candidate onset AND a candidate offset -- the cleanest ablation of
"does their candidate-generation + AgglomerativeClustering approach help
independent of whose embeddings it's given," at the cost of a much larger
candidate set than MoEmb's own (motif/boundary-filtered) version, bounded
only by the same n_context/min_notes window their_discovery() already uses.

Reuses align_refine.py's note_embeddings() (whole-piece encode, matches the
already-validated pattern used everywhere else in this project) and
baseline_moemb.py's their_discovery() directly (no duplicated logic).
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import sys, os, json, time
import numpy as np

# (repo code folders are on sys.path via paths.add_code_paths())
import torch
torch.set_num_threads(int(os.environ.get("TDO_NUM_THREADS", "1")))
from torch_geometric.data import Batch

from urpattern_eval import load_model, load_piece, _note_lookup, true_patterns_for_mir_eval, DEVICE
from urpattern_eval_concatenated import concatenate_parts, build_graph
from baseline_moemb import their_discovery, score, THEIR_N_CONTEXT, THEIR_MIN_NOTES, THEIR_MIN_CLUSTER
from qualifying_pieces import QUALIFYING_26


def note_embeddings(model, piece_dict):
    """Whole-piece per-note embeddings in time order, + the note ids.
    Inlined from align_refine.py (kept independent rather than imported, so
    this script doesn't also need align_refine.py's own local_alignment.py/
    smith_waterman dependency, which nothing here uses)."""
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

TISMIR     = _os.path.join(_P.PRETRAIN_SCRATCH, "4bar-2beat-rhythm-pitch-top20/epoch37-step357826-val_loss3.4517.ckpt")
TISMIR_CFG = _os.path.join(_P.PRETRAIN_SCRATCH, "4bar-2beat-rhythm-pitch-top20/config.yaml")
V24 = _P.run_path("40songs_1bar_v24_tismir_cpu/backbone_finetuned.ckpt")
V25 = _P.run_path("40songs_1bar_v25_noteloss_cpu/backbone_finetuned.ckpt")
_KNOWN = {
    "tismir": (TISMIR, TISMIR_CFG),
    "v24":    (V24, TISMIR_CFG),
    "v25":    (V25, TISMIR_CFG),
}
CKPTS = [(n, *_KNOWN[n]) for n in os.environ.get("TDO_CKPTS", "tismir").split(",")]

THRESHOLDS = [float(x) for x in os.environ.get("TDO_THRESH", "0.3,0.4,0.5,0.6,0.7").split(",")]
MAX_CANDIDATES = int(os.environ.get("TDO_MAX_CANDIDATES", "20000"))  # skip a piece if the all-notes-as-candidates blowup is too large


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
                H, ids, lookup = note_embeddings(model, piece_dict)
                if H is None:
                    print(f"    skip {p}: no usable graph", flush=True); continue
                n = len(ids)
                onsets = [lookup[ids[t]][0] for t in range(n)]
                is_motif = np.ones(n, dtype=bool)
                is_start = np.ones(n, dtype=bool)
                is_end = np.ones(n, dtype=bool)
                # candidate count check (n onsets x n offsets, pruned by n_context) --
                # cheap upper bound via the onset-count x avg-notes-per-context-window
                # heuristic isn't exact, so just try the smallest threshold's candidate
                # build and bail if it's already too big, rather than guess up front.
                cache[p] = (is_motif, is_start, is_end, H, onsets, ids, lookup,
                            true_patterns_for_mir_eval(piece_dict, p))
            except Exception as e:
                print(f"    !!! {p}: {type(e).__name__}: {e}", flush=True)
        del model

        for thresh in THRESHOLDS:
            key = f"{ck_name}|theirs_on_ours|thresh{thresh}"
            acc, npat = [], []
            t0 = time.time()
            for p, (is_motif, is_start, is_end, H, onsets, ids, lookup, ref) in cache.items():
                try:
                    est = their_discovery(is_motif, is_start, is_end, H, onsets, ids, lookup, thresh,
                                          n_context=THEIR_N_CONTEXT, min_notes=THEIR_MIN_NOTES,
                                          min_cluster_num=THEIR_MIN_CLUSTER)
                    npat.append(len(est))
                    s = score(ref, est)
                    if s:
                        acc.append(s)
                except Exception as e:
                    print(f"    !!! {p} [thresh={thresh}]: {type(e).__name__}: {e}", flush=True)
            if acc:
                a = np.mean(acc, axis=0)
                nz = sum(1 for x in acc if x[1] > 0)
                results[key] = dict(est=a[0], occ=a[1], tl=a[2],
                                    est_p=a[3], est_r=a[4], occ_p=a[5], occ_r=a[6],
                                    tl_p=a[7], tl_r=a[8], nonzero=nz, n=len(acc),
                                    mean_patterns=float(np.mean(npat)))
                print(f"  thresh={thresh:.2f}  Est={a[0]:.3f}(P={a[3]:.3f} R={a[4]:.3f})  "
                      f"Occ={a[1]:.3f}(P={a[5]:.3f} R={a[6]:.3f})  3L={a[2]:.3f}(P={a[7]:.3f} R={a[8]:.3f})"
                      f"  Occ>0 {nz}/{len(acc)}  pats/piece={np.mean(npat):.0f}  ({time.time()-t0:.0f}s)",
                      flush=True)

    print(f"\n{'='*90}\nSUMMARY  (ours 5-note headline: Occ 0.344 | MoEmb theirs-on-their-emb: Occ 0.163)\n{'='*90}")
    for k in sorted(results, key=lambda x: -results[x]["occ"])[:20]:
        r = results[k]
        print(f"{k:36s} Est={r['est']:.3f} Occ={r['occ']:.3f} 3L={r['tl']:.3f}  "
              f"Occ>0 {r['nonzero']}/{r['n']}  pats={r['mean_patterns']:.0f}")

    out = os.path.join(os.environ.get("TDO_OUT_DIR", os.getcwd()), "their_discovery_on_ours.json")
    json.dump(results, open(out, "w"), indent=2)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
