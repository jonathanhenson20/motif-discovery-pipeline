#!/usr/bin/env python3
"""
BASELINE: LBDM (Local Boundary Detection Model, Cambouropoulos 2001,
"Musical Parallelism and Melodic Segmentation") on the 26-piece qualifying
set. The standard, purpose-built symbolic-melody segmentation baseline --
no learning, no embeddings, just pitch-interval and IOI change detection.
Chosen over G-PELT/Laplacian/BIC (see project_boundary_detection_todo.md
memory) as the next boundary-detection method to actually implement, since
it's the one most conspicuously missing from the baseline table.

Algorithm (per adjacent-note-pair feature sequence x[0..n-2], e.g. pitch
interval or IOI):
  r[i] = |x[i-1] - x[i]| / (x[i-1] + x[i])      degree of change
  s[i] = r[i] * (x[i-1] + x[i])                  boundary strength
for i = 1 .. len(x)-2, which lines up with note index i+1 in the original
n-note sequence (x[i-1] is the gap before note i, x[i] the gap after).
Combine pitch-interval and IOI profiles with weights, peak-pick for
boundaries, then segment and group exactly like novelty_curve_compare.py --
LBDM only proposes WHERE segments start/end, not which ones recur, so the
grouping step (cosine similarity over a zero-padded pitch-interval vector +
mean IOI, Otsu threshold, same as everywhere else) is our own addition, kept
deliberately non-learned (no checkpoint) to keep this a fair classical
baseline.

Numbers to beat (26-piece qualifying set, Occ-F is the only trustworthy metric):
  ours, 5-note fixed windows   Est 0.776 / Occ 0.344 / 3L 0.354, 24/26
  SIATECCompress-BB            Est 0.502 / Occ 0.296 / 3L 0.227, 22/26
  novelty curve (ours, v24)    Est 0.667 / Occ 0.197 / 3L 0.264, 17/26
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from urpattern_eval import (
    load_piece, _note_lookup, true_patterns_for_mir_eval,
    auto_threshold, cluster_windows,
)
from urpattern_eval_concatenated import concatenate_parts
from qualifying_pieces import QUALIFYING_26
from pattern_dump import PatternDump
import mir_eval.pattern as mp

PROMINENCES  = [float(x) for x in os.environ.get("LBDM_PROM", "0.05,0.1,0.15,0.25").split(",")]
MIN_DISTANCE = [int(x) for x in os.environ.get("LBDM_DIST", "2,3,5").split(",")]
IOI_WEIGHT   = float(os.environ.get("LBDM_W_IOI", "0.5"))
PITCH_WEIGHT = float(os.environ.get("LBDM_W_PITCH", "0.5"))
MIN_RECURRENCE = int(os.environ.get("LBDM_MIN_RECUR", "2"))
MAX_IVL_LEN  = int(os.environ.get("LBDM_MAX_IVL_LEN", "16"))


def note_sequence(piece_dict):
    """Notes in time order -> (midi_idx list, onsets, pitches, durs, lookup)."""
    lookup = _note_lookup(piece_dict)
    concat_dict, *_ = concatenate_parts(piece_dict)
    notes = []
    for m in concat_dict["measures"]:
        for nn in m["notes"]:
            i = nn.get("midi_idx")
            if i in lookup:
                notes.append((lookup[i][0], i, nn.get("dur", 1.0)))
    notes.sort()
    midi_idx = [i for _, i, _ in notes]
    durs = [d for _, _, d in notes]
    onsets = [lookup[i][0] for i in midi_idx]
    pitches = [lookup[i][1] for i in midi_idx]
    return midi_idx, onsets, pitches, durs, lookup


def boundary_strength(x, eps=1e-6):
    """Cambouropoulos degree-of-change/boundary-strength profile.
    x: array of n-1 adjacent-pair feature values (e.g. |pitch interval|, IOI).
    Returns an array of length n-2, index i <-> note index i+1 in the
    original n-note sequence (0-indexed)."""
    x = np.asarray(x, dtype=float)
    if len(x) < 3:
        return np.zeros(0)
    a, b = x[:-1], x[1:]
    denom = a + b
    r = np.where(denom > eps, np.abs(a - b) / np.maximum(denom, eps), 0.0)
    s = r * denom
    return s


def lbdm_profile(pitches, onsets, w_pitch=0.5, w_ioi=0.5):
    n = len(pitches)
    if n < 4:
        return np.zeros(0)
    pitch_ivl = np.abs(np.diff(pitches)).astype(float)          # len n-1
    ioi = np.maximum(np.diff(onsets), 1e-3).astype(float)        # len n-1
    s_pitch = boundary_strength(pitch_ivl)
    s_ioi = boundary_strength(ioi)
    m = min(len(s_pitch), len(s_ioi))
    s_pitch, s_ioi = s_pitch[:m], s_ioi[:m]

    def norm(v):
        mx = v.max() if len(v) and v.max() > 0 else 1.0
        return v / mx
    profile = w_pitch * norm(s_pitch) + w_ioi * norm(s_ioi)
    return profile   # index i <-> note index i+1


def segments_from_profile(n, profile, min_prominence, min_distance):
    if len(profile) == 0:
        return [(0, n)]
    peaks, _ = find_peaks(profile, prominence=min_prominence, distance=max(1, min_distance))
    # profile[i] <-> note index i+1
    note_boundaries = sorted(set([0] + [int(p) + 1 for p in peaks] + [n]))
    return [(note_boundaries[i], note_boundaries[i + 1]) for i in range(len(note_boundaries) - 1)
            if note_boundaries[i + 1] > note_boundaries[i]]


def segment_features(segments, pitches, onsets, max_len=MAX_IVL_LEN):
    """Non-learned segment representation: zero-padded, clipped pitch-interval
    vector (transposition-sensitive but shape-comparable across segments of
    different lengths) + mean IOI, z-normalized and cosine-compared -- kept
    deliberately simple/classical, no embeddings, matching LBDM's own spirit."""
    feats = []
    for i0, i1 in segments:
        seg_pitch = pitches[i0:i1]
        seg_onset = onsets[i0:i1]
        ivl = np.diff(seg_pitch).astype(float) if len(seg_pitch) > 1 else np.zeros(1)
        ivl = np.clip(ivl, -12, 12)
        vec = np.zeros(max_len)
        vec[:min(len(ivl), max_len)] = ivl[:max_len]
        mean_ioi = float(np.mean(np.diff(seg_onset))) if len(seg_onset) > 1 else 0.0
        feats.append(np.concatenate([vec, [mean_ioi]]))
    feats = np.array(feats)
    centered = feats - feats.mean(axis=0, keepdims=True)
    nrm = np.linalg.norm(centered, axis=1, keepdims=True); nrm[nrm == 0] = 1.0
    centered = centered / nrm
    return centered @ centered.T


def cluster_and_group(segments, sim, midi_idx, lookup, min_recurrence=2):
    if len(segments) < 2:
        return []
    threshold = auto_threshold(sim)
    labels = cluster_windows(sim, threshold)
    by_cluster = defaultdict(list)
    for (i0, i1), c in zip(segments, labels):
        by_cluster[c].append((i0, i1))
    patterns = []
    for c, spans in by_cluster.items():
        if len(spans) < min_recurrence:
            continue
        occs = []
        for i0, i1 in spans:
            occ = sorted(lookup[midi_idx[t]] for t in range(i0, i1) if midi_idx[t] in lookup)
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
    cache = {}
    for p in pieces:
        try:
            piece_dict = load_piece(p)
            midi_idx, onsets, pitches, durs, lookup = note_sequence(piece_dict)
            if len(midi_idx) < 10:
                continue
            profile = lbdm_profile(pitches, onsets, PITCH_WEIGHT, IOI_WEIGHT)
            cache[p] = (midi_idx, onsets, pitches, lookup, profile,
                        true_patterns_for_mir_eval(piece_dict, p))
        except Exception as e:
            print(f"  !!! {p}: {type(e).__name__}: {e}", flush=True)

    results = {}
    DUMP_KEY = os.environ.get('LBDM_DUMP_KEY', 'lbdm|prom0.05|dist3')   # best config by Occ
    dump = PatternDump(os.environ.get('LBDM_OUT_DIR'), 'lbdm')
    for prom in PROMINENCES:
        for dist in MIN_DISTANCE:
            key = f"lbdm|prom{prom}|dist{dist}"
            acc, npat, nseg = [], [], []
            t0 = time.time()
            for p, (midi_idx, onsets, pitches, lookup, profile, ref) in cache.items():
                try:
                    segs = segments_from_profile(len(midi_idx), profile, prom, dist)
                    nseg.append(len(segs))
                    sim = segment_features(segs, pitches, onsets)
                    est = cluster_and_group(segs, sim, midi_idx, lookup, MIN_RECURRENCE)
                    npat.append(len(est))
                    if key == DUMP_KEY:
                        dump.add(p, est)
                    s = score(ref, est)
                    if s:
                        acc.append(s)
                except Exception as e:
                    print(f"  !!! {p} [{key}]: {type(e).__name__}: {e}", flush=True)
            if acc:
                a = np.mean(acc, axis=0)
                nz = sum(1 for x in acc if x[1] > 0)
                results[key] = dict(est=a[0], occ=a[1], tl=a[2], nonzero=nz,
                                     n=len(acc), mean_patterns=float(np.mean(npat)),
                                     mean_segments=float(np.mean(nseg)))
                print(f"  {key:26s} Est={a[0]:.3f} Occ={a[1]:.3f} 3L={a[2]:.3f}"
                      f"  Occ>0 {nz}/{len(acc)}  segs/piece={np.mean(nseg):.0f}"
                      f"  pats/piece={np.mean(npat):.0f}  ({time.time()-t0:.0f}s)", flush=True)

    print(f"\n{'='*90}\nSUMMARY  (fixed 5-note: Est 0.776 Occ 0.344 | SIATEC-BB 0.296 | novelty curve 0.197 | VMO 0.136)\n{'='*90}")
    print(f"{'config':22s} {'Est':>6} {'Occ':>6} {'3L':>6} {'Occ>0':>7} {'segs':>6} {'pats':>6}")
    for k in sorted(results, key=lambda x: -results[x]["occ"]):
        r = results[k]
        print(f"{k:22s} {r['est']:6.3f} {r['occ']:6.3f} {r['tl']:6.3f}"
              f"  {r['nonzero']:3d}/{r['n']:-3d} {r['mean_segments']:6.0f} {r['mean_patterns']:6.0f}")

    dump.save()
    out = os.path.join(os.environ.get("LBDM_OUT_DIR", os.getcwd()), "baseline_lbdm.json")
    json.dump(results, open(out, "w"), indent=2)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
