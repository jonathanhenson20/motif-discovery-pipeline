#!/usr/bin/env python3
"""Per-piece Est/Occ/3L (F, P, R) for saved discovery_patterns.json files.

Mentor status report (2026-12-08): MoEmb's per-piece discovery scores were only
printed for some runs (frozen MoEmb on URPattern never was). This rescoring
reads the saved patterns and the annotations, loads no model, and uses the
same mir_eval calls as discover_ours.py / encoding_context_compare.score.

    python report_rescore.py --out results/report_rescore/urp.json \
        --methods moemb_frozen=results/discovery/moemb/discovery_patterns.json ...
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import argparse, json, os
import mir_eval.pattern as mp
from urpattern_eval import load_piece, true_patterns_for_mir_eval
from qualifying_pieces import QUALIFYING_26

ap = argparse.ArgumentParser()
ap.add_argument("--methods", nargs="+", required=True)
ap.add_argument("--pieces", nargs="*", default=None)
ap.add_argument("--out", required=True)
a = ap.parse_args()
out = {}
for item in a.methods:
    label, _, path = item.partition("=")
    pats = json.load(open(path))["pieces"]
    res = {}
    for p in (a.pieces or QUALIFYING_26):
        est = [[[tuple(pt) for pt in occ] for occ in pat] for pat in pats.get(p, [])]
        est = [pat for pat in est if len(pat) >= 2]
        ref = true_patterns_for_mir_eval(load_piece(p), p)
        if not ref:
            continue
        if not est:
            res[p] = dict(est=0.0, occ=0.0, tl=0.0, n_patterns=0)
        else:
            ef, ep, er = mp.establishment_FPR(ref, est)
            of, op, orr = mp.occurrence_FPR(ref, est)
            tf, tp, tr = mp.three_layer_FPR(ref, est)
            res[p] = dict(est=ef, occ=of, tl=tf, est_p=ep, est_r=er, occ_p=op, occ_r=orr,
                          tl_p=tp, tl_r=tr, n_patterns=len(est))
        print(f"{label:16s} {p:36s} Occ={res[p]['occ']:.3f} Est={res[p]['est']:.3f} pats={res[p]['n_patterns']}", flush=True)
    n = len(res)
    print(f"{label}: mean Occ={sum(r['occ'] for r in res.values())/max(n,1):.3f} over {n} pieces", flush=True)
    out[label] = res
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(out, open(a.out, "w"), indent=1)
print("wrote", a.out)
