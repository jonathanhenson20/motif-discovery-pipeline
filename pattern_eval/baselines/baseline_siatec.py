#!/usr/bin/env python3
"""
BASELINE: SIATECCompress (+ Segment / BB output variants), Meredith, MIREX 2013.

A REIMPLEMENTATION from the published pseudocode in "COSIATEC and
SIATECCompress: Pattern discovery by geometric compression" (Figures 3, 5, 6, 7),
not a wrapper around OMNISIA -- that ships as an Eclipse project needing a
toolchain we do not have here, and the algorithm is fully specified in the paper.

Pipeline (Figure 6):
  1. vector table over the point set
  2. group equal difference vectors -> maximal translatable patterns (MTPs)
  3. TEC of each MTP: every translation mapping it wholly inside the dataset
  4. sort TECs by quality (Figure 5: compression ratio, then bounding-box
     compactness, then covered-set size, then pattern size, then width, then area)
  5. greedily select TECs until the dataset is covered (Figure 7)

Output variants (paper section 7):
  plain    occurrences are the translated MTP points themselves
  segment  each occurrence is replaced by ALL dataset points in the time span
           it covers  <- SIATECCompressSegment, the paper's best-scoring variant
  bb       each occurrence is replaced by all points in its time x pitch box

Points are (onset, MIDI pitch). Meredith uses morphetic pitch, computing it from
chromatic via PS13s1 when unavailable; we use chromatic directly, which is the
documented fallback and affects only how spellings/inversions align.

Baseline to beat: ours at 5-note windows, Est 0.776 / Occ 0.344 / 3L 0.354,
24/26 pieces non-zero. VMO baseline: Occ 0.136.
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import sys, os, json, time
import numpy as np

# (repo code folders are on sys.path via paths.add_code_paths())
from urpattern_eval import load_piece, _note_lookup, true_patterns_for_mir_eval
from qualifying_pieces import QUALIFYING_26
from pattern_dump import PatternDump
import mir_eval.pattern as mp

MIN_MTP_POINTS = int(os.environ.get("SIA_MIN_POINTS", "3"))
# 0 = no cap. A cap truncates by PATTERN SIZE before the quality sort, which is
# backwards from the algorithm: at 4000 on Bach-Invention1 (11482 MTPs) Segment
# scored 0.078 and lost to plain; uncapped it scores 0.300 and beats plain,
# restoring the ordering Meredith reports. Runtime cost was 2s -> 4s.
MAX_MTPS       = int(os.environ.get("SIA_MAX_MTPS", "0"))
VARIANTS       = os.environ.get("SIA_VARIANTS", "plain,segment,bb").split(",")
DUMP_VARIANT   = os.environ.get("SIA_DUMP_VARIANT", "bb")   # which output variant to save for the maps
TIME_SCALE     = 1000


def point_set(piece_dict):
    lookup = _note_lookup(piece_dict)
    pts = sorted({(int(round(o * TIME_SCALE)), int(p)) for o, p in lookup.values()})
    return np.array(pts, dtype=np.int64), lookup


def _encode(a):
    return a[:, 0] * 4096 + (a[:, 1] + 1024)


def compute_mtps(D, min_points, max_mtps):
    """Maximal translatable patterns via the sorted vector table (Figure 3).

    For every pair i>j the vector p_i - p_j is recorded against j; a run of
    equal vectors in the sorted table is exactly MTP(v).
    """
    n = len(D)
    ii, jj = np.triu_indices(n, k=1)
    vecs = D[ii] - D[jj]
    key = vecs[:, 0] * 4096 + (vecs[:, 1] + 1024)
    order = np.argsort(key, kind="stable")
    key_s, src = key[order], jj[order]
    bounds = np.flatnonzero(np.diff(key_s)) + 1
    groups = np.split(src, bounds)
    starts = np.split(np.arange(len(key_s)), bounds)
    mtps = [(vecs[order[s[0]]], g) for s, g in zip(starts, groups) if len(g) >= min_points]
    mtps.sort(key=lambda t: -len(t[1]))
    return mtps if max_mtps <= 0 else mtps[:max_mtps]


def tec_translators(P, D_enc, D):
    """Every v with P + v a subset of D; candidates are d - P[0] for d in D.

    Fully vectorised: builds the (n_candidates, |P|) grid of translated points
    in one shot and does a single membership test, rather than one numpy call
    per candidate -- the per-call Python overhead dominated everything else.
    """
    cand = D - P[0]                                   # (n, 2)
    trans = cand[:, None, :] + P[None, :, :]          # (n, |P|, 2)
    enc = trans[:, :, 0] * 4096 + (trans[:, :, 1] + 1024)
    ok = np.isin(enc, D_enc).all(axis=1)
    return list(cand[ok])


def build_tecs(D, mtps):
    D_enc = np.sort(_encode(D))
    tecs = []
    for _vec, idx in mtps:
        P = D[np.array(sorted(idx))]
        trans = tec_translators(P, D_enc, D)
        if len(trans) < 2:
            continue
        Vt = np.asarray(trans)                        # (t, 2)
        allpts = (Vt[:, None, :] + P[None, :, :]).reshape(-1, 2)
        cov = set(map(tuple, np.unique(allpts, axis=0)))
        denom = len(P) + len(trans) - 1
        cr = len(cov) / denom if denom > 0 else 0.0
        lo, hi = P.min(axis=0), P.max(axis=0)
        inbox = ((D[:, 0] >= lo[0]) & (D[:, 0] <= hi[0]) &
                 (D[:, 1] >= lo[1]) & (D[:, 1] <= hi[1])).sum()
        tecs.append(dict(P=P, V=trans, cov=cov, cr=cr,
                         compact=(len(P) / inbox if inbox else 0.0),
                         width=int(hi[0] - lo[0]),
                         area=int((hi[0] - lo[0] + 1) * (hi[1] - lo[1] + 1))))
    tecs.sort(key=lambda t: (-t["cr"], -t["compact"], -len(t["cov"]),
                             -len(t["P"]), t["width"], t["area"]))
    return tecs


def compute_encoding(D, tecs):
    """Figure 7: greedily take TECs that pay for themselves until D is covered."""
    covered, out, total = set(), [], len(D)
    for t in tecs:
        if len(t["cov"] - covered) > len(t["P"]) + len(t["V"]) - 1:
            out.append(t)
            covered |= t["cov"]
            if len(covered) >= total:
                break
    return out


def occurrences(t, D, variant):
    occs = []
    for v in t["V"]:
        Q = t["P"] + v
        if variant == "plain":
            pts = Q
        else:
            lo, hi = Q.min(axis=0), Q.max(axis=0)
            if variant == "segment":
                m = (D[:, 0] >= lo[0]) & (D[:, 0] <= hi[0])
            else:
                m = ((D[:, 0] >= lo[0]) & (D[:, 0] <= hi[0]) &
                     (D[:, 1] >= lo[1]) & (D[:, 1] <= hi[1]))
            pts = D[m]
        if len(pts):
            occs.append(sorted((o / TIME_SCALE, p) for o, p in map(tuple, pts)))
    return occs


def score(ref, est):
    if not ref or not est:
        return None
    est_f, est_p, est_r = mp.establishment_FPR(ref, est)
    occ_f, occ_p, occ_r = mp.occurrence_FPR(ref, est)
    tl_f, tl_p, tl_r = mp.three_layer_FPR(ref, est)
    return (est_f, occ_f, tl_f, est_p, est_r, occ_p, occ_r, tl_p, tl_r)


def main():
    pieces = sys.argv[1:] or QUALIFYING_26
    dump = PatternDump(os.environ.get('SIA_OUT_DIR'), 'siatec_' + DUMP_VARIANT)
    acc = {v: [] for v in VARIANTS}
    npat = {v: [] for v in VARIANTS}
    for p in pieces:
        t0 = time.time()
        try:
            piece_dict = load_piece(p)
            D, _lookup = point_set(piece_dict)
            ref = true_patterns_for_mir_eval(piece_dict, p)
            mtps = compute_mtps(D, MIN_MTP_POINTS, MAX_MTPS)
            tecs = build_tecs(D, mtps)
            enc = compute_encoding(D, tecs)
            for v in VARIANTS:
                est = [o for o in (occurrences(t, D, v) for t in enc) if len(o) >= 2]
                npat[v].append(len(est))
                if v == DUMP_VARIANT:
                    dump.add(p, est)
                s = score(ref, est)
                if s:
                    acc[v].append(s)
            print("  %-36s n=%5d mtps=%5d tecs=%5d enc=%4d  (%.0fs)" %
                  (p, len(D), len(mtps), len(tecs), len(enc), time.time() - t0), flush=True)
        except Exception as e:
            print("  !!! %s: %s: %s" % (p, type(e).__name__, e), flush=True)

    results = {}
    print("\n" + "=" * 80)
    print("SUMMARY   (ours 5-note: Est 0.776 Occ 0.344 3L 0.354, 24/26 | VMO Occ 0.136)")
    print("=" * 80)
    print("%-26s %6s %6s %6s %6s %6s %6s %6s %6s %6s %8s %6s" %
          ("variant", "Est-P", "Est-R", "Est-F", "Occ-P", "Occ-R", "Occ-F", "3L-P", "3L-R", "3L-F", "Occ>0", "pats"))
    for v in VARIANTS:
        if acc[v]:
            a = np.mean(acc[v], axis=0)
            nz = sum(1 for x in acc[v] if x[1] > 0)
            results["siateccompress_" + v] = dict(est=a[0], occ=a[1], tl=a[2],
                                                  est_p=a[3], est_r=a[4], occ_p=a[5], occ_r=a[6],
                                                  tl_p=a[7], tl_r=a[8],
                                                  nonzero=nz, n=len(acc[v]),
                                                  mean_patterns=float(np.mean(npat[v])))
            print("SIATECCompress-%-11s %6.3f %6.3f %6.3f %6.3f %6.3f %6.3f %6.3f %6.3f %6.3f  %3d/%-3d %6.0f" %
                  (v, a[3], a[4], a[0], a[5], a[6], a[1], a[7], a[8], a[2], nz, len(acc[v]), np.mean(npat[v])))

    out = os.path.join(os.environ.get("SIA_OUT_DIR", os.getcwd()), "baseline_siatec.json")
    dump.save()
    json.dump(results, open(out, "w"), indent=2)
    print("\nwrote " + out)


if __name__ == "__main__":
    main()
