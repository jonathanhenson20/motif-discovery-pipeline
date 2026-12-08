#!/usr/bin/env python3
"""
BASELINE: Variable Markov Oracle (Wang & Dubnov) on the 26-piece qualifying set.

A factor-oracle / suffix-automaton over the note sequence -- statistical and
unsupervised, but not deep learning. Scored through the SAME mir_eval.pattern
path as everything else, so the numbers sit directly beside ours.

  vmo.VMO.oracle.build_oracle(seq, flag='f')  -> FACTOR oracle over discrete symbols
      NB flag='f' is the one for symbolic input. 'a' (audio oracle) and 'v'
      expect continuous features with a distance threshold; handed integer
      symbols they build a degenerate oracle -- all lrs zero, every suffix link
      pointing at the root -- and find_repeated_patterns then returns nothing
      even for a sequence that is obviously periodic. Verified on [1,2,3,4]*3:
      flag='f' recovers all three occurrences, 'a' and 'v' recover none.
  vmo.analysis.find_repeated_patterns(oracle, lower=L)
      -> [[end_positions], length] per pattern; an occurrence ending at oracle
         state P with length L covers sequence indices P-L .. P-1 (states are
         1-indexed, state 0 is the root).

Symbol representations (a baseline's whole character sits here):
  pitch     absolute MIDI note number      -- exact repeats only, no transposition
  interval  pitch[i]-pitch[i-1], clipped   -- transposition invariant
  contour   sign of the interval           -- coarsest, most permissive
  ivl_dur   interval x duration class      -- pitch + rhythm jointly

Baseline to beat: our 5-note fixed windows, Est 0.776 / Occ 0.344 / 3L 0.354,
24/26 pieces non-zero.
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import sys, os, json, time
import numpy as np

# (repo code folders are on sys.path via paths.add_code_paths())
from urpattern_eval import (
    load_piece, _note_lookup, true_patterns_for_mir_eval,
)
from urpattern_eval_concatenated import concatenate_parts
from qualifying_pieces import QUALIFYING_26
from pattern_dump import PatternDump
import mir_eval.pattern as mp
import vmo.analysis as va
from vmo.VMO.oracle import build_oracle

REPRS = os.environ.get("VMO_REPRS", "pitch,interval,contour,ivl_dur").split(",")
LOWERS = [int(x) for x in os.environ.get("VMO_LOWERS", "2,3,4,6").split(",")]
FLAG = os.environ.get("VMO_FLAG", "f")   # 'f' = factor oracle; see module docstring


def note_sequence(piece_dict):
    """Notes in time order -> (midi_idx list, (onset, pitch) list)."""
    lookup = _note_lookup(piece_dict)
    concat_dict, *_ = concatenate_parts(piece_dict)
    notes = []
    for m in concat_dict["measures"]:
        for nn in m["notes"]:
            i = nn.get("midi_idx")
            if i in lookup:
                notes.append((lookup[i][0], i, nn.get("dur", 1.0)))
    notes.sort()
    return [i for _, i, _ in notes], [d for _, _, d in notes], lookup


def symbolise(midi_idx, durs, lookup, repr_name):
    """-> list of int symbols, one per note (aligned with midi_idx)."""
    pitches = [lookup[i][1] for i in midi_idx]
    if repr_name == "pitch":
        return list(pitches)
    ivl = [0] + [int(np.clip(pitches[k] - pitches[k - 1], -12, 12)) for k in range(1, len(pitches))]
    if repr_name == "interval":
        return [v + 12 for v in ivl]
    if repr_name == "contour":
        return [int(np.sign(v)) + 1 for v in ivl]
    if repr_name == "ivl_dur":
        dcls = [int(np.clip(round(np.log2(max(d, 1e-3)) * 2) + 4, 0, 8)) for d in durs]
        return [(v + 12) * 9 + c for v, c in zip(ivl, dcls)]
    raise ValueError(f"unknown representation: {repr_name}")


def patterns_from_oracle(pattern_list, midi_idx, lookup):
    """VMO pattern list -> mir_eval patterns (list of patterns, each a list of
    occurrences, each a list of (onset, midi))."""
    n = len(midi_idx)
    out = []
    for positions, length in pattern_list:
        if length < 1:
            continue
        occs = []
        for p in positions:
            end = p - 1                      # oracle state -> sequence index
            start = end - length + 1
            if start < 0 or end >= n:
                continue
            occ = sorted(lookup[midi_idx[t]] for t in range(start, end + 1)
                         if midi_idx[t] in lookup)
            if occ:
                occs.append(occ)
        if len(occs) >= 2:                   # a pattern must actually recur
            out.append(occs)
    return out


def score(ref, est):
    if not ref or not est:
        return None
    est_f, est_p, est_r = mp.establishment_FPR(ref, est)
    occ_f, occ_p, occ_r = mp.occurrence_FPR(ref, est)
    tl_f, tl_p, tl_r = mp.three_layer_FPR(ref, est)
    return (est_f, occ_f, tl_f, est_p, est_r, occ_p, occ_r, tl_p, tl_r)


def main():
    pieces = sys.argv[1:] or QUALIFYING_26
    cache = {}
    for p in pieces:
        try:
            piece_dict = load_piece(p)
            midi_idx, durs, lookup = note_sequence(piece_dict)
            if len(midi_idx) < 10:
                continue
            cache[p] = (midi_idx, durs, lookup, true_patterns_for_mir_eval(piece_dict, p))
        except Exception as e:
            print(f"  !!! {p}: {type(e).__name__}: {e}", flush=True)

    results = {}
    DUMP_KEY = os.environ.get('VMO_DUMP_KEY', 'vmo|contour|lower3')   # best config by Occ
    dump = PatternDump(os.environ.get('VMO_OUT_DIR'), 'vmo')
    for rep in REPRS:
        for lower in LOWERS:
            key = f"vmo|{rep}|lower{lower}"
            acc, npat = [], []
            t0 = time.time()
            for p, (midi_idx, durs, lookup, ref) in cache.items():
                try:
                    seq = symbolise(midi_idx, durs, lookup, rep)
                    oracle = build_oracle(seq, flag=FLAG)
                    plist = va.find_repeated_patterns(oracle, lower=lower)
                    est = patterns_from_oracle(plist, midi_idx, lookup)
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
                results[key] = dict(est=a[0], occ=a[1], tl=a[2],
                                    est_p=a[3], est_r=a[4], occ_p=a[5], occ_r=a[6],
                                    tl_p=a[7], tl_r=a[8], nonzero=nz,
                                    n=len(acc), mean_patterns=float(np.mean(npat)))
                print(f"  {key:26s} Est={a[0]:.3f}(P={a[3]:.3f} R={a[4]:.3f}) "
                      f"Occ={a[1]:.3f}(P={a[5]:.3f} R={a[6]:.3f}) "
                      f"3L={a[2]:.3f}(P={a[7]:.3f} R={a[8]:.3f})"
                      f"  Occ>0 {nz}/{len(acc)}  pats/piece={np.mean(npat):.0f}"
                      f"  ({time.time()-t0:.0f}s)", flush=True)

    print(f"\n{'='*80}\nSUMMARY   (ours: 5-note windows Est 0.776 Occ 0.344 3L 0.354, 24/26)\n{'='*80}")
    print(f"{'config':28s} {'Est-P':>6} {'Est-R':>6} {'Est-F':>6} {'Occ-P':>6} {'Occ-R':>6} {'Occ-F':>6} "
          f"{'3L-P':>6} {'3L-R':>6} {'3L-F':>6} {'Occ>0':>7} {'pats':>6}")
    for k in sorted(results, key=lambda x: -results[x]["occ"])[:30]:
        r = results[k]
        print(f"{k:28s} {r['est_p']:6.3f} {r['est_r']:6.3f} {r['est']:6.3f} "
              f"{r['occ_p']:6.3f} {r['occ_r']:6.3f} {r['occ']:6.3f} "
              f"{r['tl_p']:6.3f} {r['tl_r']:6.3f} {r['tl']:6.3f}"
              f"  {r['nonzero']:3d}/{r['n']:-3d} {r['mean_patterns']:6.0f}")

    dump.save()
    out = os.path.join(os.environ.get("VMO_OUT_DIR", os.getcwd()), "baseline_vmo.json")
    json.dump(results, open(out, "w"), indent=2)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
