#!/usr/bin/env python3
"""
Smith-Waterman motif discovery, two front-ends over one shared DP core:

  embed  OUR METHOD -- align the piece against itself over the note-EMBEDDING
         similarity matrix from the pretrained encoder. Extents come from where
         each local alignment starts and stops, not from a window grid.
  zhu    BASELINE (Zhu et al., CMMR 2023) -- the same DP over diatonic INTERVAL
         sequences, purely symbolic, no model involved. The third non-ML
         baseline alongside VMO and SIATECCompress.

Both are scored through the same mir_eval.pattern path as everything else.

Numbers to beat (26-piece qualifying set):
  ours, 5-note fixed windows   Est 0.776 / Occ 0.344 / 3L 0.354, 24/26
  diagonal tracing (Stage A)   Est 0.450 / Occ 0.263 / 3L 0.129, 20/26
  VMO                          Est 0.510 / Occ 0.136 / 3L 0.133, 21/26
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

from urpattern_eval import load_model, load_piece, _note_lookup, true_patterns_for_mir_eval, DEVICE
from urpattern_eval_concatenated import concatenate_parts, build_graph
from local_alignment import smith_waterman, interval_score_matrix, alignments_to_patterns
from qualifying_pieces import QUALIFYING_26
import mir_eval.pattern as mp

TISMIR     = _os.path.join(_P.PRETRAIN_SCRATCH, "4bar-2beat-rhythm-pitch-top20/epoch37-step357826-val_loss3.4517.ckpt")
TISMIR_CFG = _os.path.join(_P.PRETRAIN_SCRATCH, "4bar-2beat-rhythm-pitch-top20/config.yaml")
V24 = _P.run_path("40songs_1bar_v24_tismir_cpu/backbone_finetuned.ckpt")
V25 = _P.run_path("40songs_1bar_v25_noteloss_cpu/backbone_finetuned.ckpt")
V26 = _P.run_path("v26/backbone_finetuned.ckpt")       # note-count windows (3-7 notes), new augmentation pool
V27 = _P.run_path("v27/backbone_finetuned.ckpt")       # 1-bar windows (v25 recipe), new augmentation pool
_KNOWN = {
    "tismir": (TISMIR, TISMIR_CFG),
    "v24":    (V24, TISMIR_CFG),
    "v25":    (V25, TISMIR_CFG),
    "v26":      (V26, TISMIR_CFG),      # note-unit windows + new augmentation pool
    "v27":      (V27, TISMIR_CFG),      # 1-bar windows + new augmentation pool (vs v25)
}
CKPTS = [(n, *_KNOWN[n]) for n in os.environ.get("LA_CKPTS", "tismir,v24,v25").split(",")]

MODES     = os.environ.get("LA_MODES", "embed,zhu").split(",")
# zhu (interval) grid -- these values were tuned and validated against the
# interval matrix specifically; leave as-is for that mode.
GAPS      = [float(x) for x in os.environ.get("LA_GAPS", "0.3,0.6,1.0").split(",")]
MINSCORES = [float(x) for x in os.environ.get("LA_MINSCORES", "3,5,8").split(",")]
# embed grid -- SEPARATE from zhu's, because the percentile-centred embedding
# matrix has a completely different value range/shape than the interval
# matrix (small, roughly [-1,1], not the interval matrix's clean +1/-3
# categorical values). Reusing zhu's gap/min_score defaults was the original
# bug (2-3 patterns/piece, Occ 0.014) -- never properly recalibrated. Ranges
# below are informed by diagonal_extract.py's finding that pctl90 (a LOOSE
# threshold) won there; gap/min_score are scaled down to match the smaller
# centred-similarity range.
EMBED_GAPS      = [float(x) for x in os.environ.get("LA_EMBED_GAPS", "0.05,0.1,0.2").split(",")]
EMBED_MINSCORES = [float(x) for x in os.environ.get("LA_EMBED_MINSCORES", "1,2,3").split(",")]
# was 200; that cap was BINDING in almost every configuration (same mistake as
# SIATEC's MAX_MTPS), so it silently truncated the pattern set.
MAX_ALIGN = int(os.environ.get("LA_MAX_ALIGN", "2000"))
# mismatch must be harsher than it looks: interval sequences in tonal music have
# a small effective alphabet (steps dominate), so spurious matches let an
# alignment over-extend. At mismatch=-1 the median span was 23 notes against
# true occurrences of 7; at -3 it lands on 7. The gap penalty must also exceed
# |mismatch|, or the DP inserts gaps to skip mismatches and chains the whole
# piece into one alignment.
MISMATCH  = float(os.environ.get("LA_MISMATCH", "-3.0"))
# percentile(s) used to centre the embedding similarity matrix (see
# embedding_sim) -- now SWEEPABLE (was a single fixed 97, never tuned).
# diagonal_extract.py's best setting was pctl90 (loose); sweeping 85-93 here
# to bracket that.
EMBED_PCTLS = [float(x) for x in os.environ.get("LA_EMBED_PCTLS", "85,90,93").split(",")]
MASK_BAND = int(os.environ.get("LA_MASK_BAND", "4"))


def ordered_notes(piece_dict):
    """Note ids in TIME order, plus the lookup. Time order is what makes an
    alignment along the sequence meaningful."""
    lookup = _note_lookup(piece_dict)
    concat, *_ = concatenate_parts(piece_dict)
    rows = []
    for m in concat["measures"]:
        for n in m["notes"]:
            i = n.get("midi_idx")
            if i in lookup:
                rows.append((lookup[i][0], i))
    rows.sort()
    return [i for _, i in rows], lookup


def raw_embedding_sim(model, piece_dict, ids):
    """Whole-piece encode -> RAW (uncentred) per-note cosine similarity, in the
    same order as `ids`. Centring now happens per-pctl in the sweep below, so
    this is computed ONCE per piece per checkpoint and reused across the whole
    EMBED_PCTLS grid instead of re-encoding for each percentile."""
    concat, *_ = concatenate_parts(piece_dict)
    g = build_graph(concat)
    if g is None or not hasattr(g, "midi_idx"):
        return None
    with torch.no_grad():
        h = model._shared_step(Batch.from_data_list([g]).to(DEVICE), infer=True)["h"].cpu().numpy()
    row_of = {int(m): r for r, m in enumerate(g.midi_idx.tolist())}
    keep = [row_of[i] for i in ids if i in row_of]
    if len(keep) < 8:
        return None
    h = h[keep]
    h = h - h.mean(axis=0, keepdims=True)
    nrm = np.linalg.norm(h, axis=1, keepdims=True); nrm[nrm == 0] = 1.0
    h = h / nrm
    return h @ h.T


def centre_embedding_sim(S, pctl):
    """Centre a raw similarity matrix on the given percentile so dissimilar
    pairs score negative -- cheap, so done per-pctl at sweep time rather than
    baked into the cached matrix."""
    p = np.percentile(S, pctl)
    return (S - p) / max(1.0 - p, 1e-3)


def interval_sim(ids, lookup):
    """Zhu-style symbolic matrix: interval sequence against itself."""
    pitches = [lookup[i][1] for i in ids]
    ivl = [0] + [int(np.clip(pitches[k] - pitches[k - 1], -12, 12))
                 for k in range(1, len(pitches))]
    return interval_score_matrix(ivl, ivl, match=1.0, mismatch=MISMATCH)


def score(ref, est):
    if not ref or not est:
        return None
    est_f, est_p, est_r = mp.establishment_FPR(ref, est)
    occ_f, occ_p, occ_r = mp.occurrence_FPR(ref, est)
    tl_f, tl_p, tl_r = mp.three_layer_FPR(ref, est)
    return (est_f, occ_f, tl_f, est_p, est_r, occ_p, occ_r, tl_p, tl_r)


def main():
    pieces = sys.argv[1:] or QUALIFYING_26
    out = os.path.join(os.environ.get("LA_OUT_DIR", os.getcwd()), "local_alignment.json")

    # RESUMABLE: reload whatever's already on disk (e.g. from a run a laptop
    # sleep/crash cut short) and skip any config whose key is already present,
    # instead of recomputing the whole sweep from scratch.
    results = {}
    if os.path.exists(out):
        try:
            results = json.load(open(out))
            print("resuming: loaded %d already-computed configs from %s" % (len(results), out), flush=True)
        except Exception as e:
            print("  !!! could not load existing %s (%s: %s) -- starting fresh" % (out, type(e).__name__, e), flush=True)

    def checkpoint_results():
        """Write results to disk after EVERY config, not just at the end --
        so a laptop sleep/crash/interrupt loses at most one in-flight config,
        not the whole (multi-hour) sweep."""
        json.dump(results, open(out, "w"), indent=2)

    # zhu needs no model -- computed once, independent of checkpoint
    zhu_cache = {}
    zhu_keys = ["zhu|gap%.2f|min%g" % (gap, ms) for gap in GAPS for ms in MINSCORES]
    if "zhu" in MODES and not all(k in results for k in zhu_keys):
        for p in pieces:
            try:
                pd_ = load_piece(p)
                ids, lookup = ordered_notes(pd_)
                if len(ids) < 10:
                    continue
                zhu_cache[p] = (ids, lookup, true_patterns_for_mir_eval(pd_, p),
                                interval_sim(ids, lookup))
            except Exception as e:
                print("  !!! %s [zhu prep]: %s: %s" % (p, type(e).__name__, e), flush=True)

        for gap in GAPS:
            for ms in MINSCORES:
                key = "zhu|gap%.2f|min%g" % (gap, ms)
                if key in results:
                    print("  %-28s (already done, skipping)" % key, flush=True)
                    continue
                acc, npat = [], []
                t0 = time.time()
                for p, (ids, lookup, ref, S) in zhu_cache.items():
                    try:
                        al = smith_waterman(S, gap=gap, min_score=ms,
                                            max_alignments=MAX_ALIGN, mask_band=MASK_BAND)
                        est = alignments_to_patterns(al, ids, lookup)
                        npat.append(len(est))
                        s_ = score(ref, est)
                        if s_:
                            acc.append(s_)
                    except Exception as e:
                        print("  !!! %s [%s]: %s: %s" % (p, key, type(e).__name__, e), flush=True)
                if acc:
                    a = np.mean(acc, axis=0)
                    nz = sum(1 for x in acc if x[1] > 0)
                    results[key] = dict(est=a[0], occ=a[1], tl=a[2],
                                        est_p=a[3], est_r=a[4], occ_p=a[5], occ_r=a[6],
                                        tl_p=a[7], tl_r=a[8], nonzero=nz,
                                        n=len(acc), mean_patterns=float(np.mean(npat)))
                    checkpoint_results()
                    print("  %-28s Est=%.3f(P=%.3f R=%.3f) Occ=%.3f(P=%.3f R=%.3f) 3L=%.3f(P=%.3f R=%.3f)"
                          "  Occ>0 %d/%d  pats=%.0f  (%.0fs)"
                          % (key, a[0], a[3], a[4], a[1], a[5], a[6], a[2], a[7], a[8],
                             nz, len(acc), np.mean(npat), time.time() - t0), flush=True)
    elif "zhu" in MODES:
        print("zhu: all %d configs already done, skipping entirely" % len(zhu_keys), flush=True)

    # embed needs the checkpoint(s) -- raw sim computed ONCE per (ckpt, piece),
    # reused across the whole EMBED_PCTLS x EMBED_GAPS x EMBED_MINSCORES grid
    if "embed" in MODES:
        for ck_name, ck, ck_cfg in CKPTS:
            ck_keys = ["%s|embed|pctl%g|gap%.2f|min%g" % (ck_name, pctl, gap, ms)
                       for pctl in EMBED_PCTLS for gap in EMBED_GAPS for ms in EMBED_MINSCORES]
            if all(k in results for k in ck_keys):
                print("\n%s: all %d configs already done, skipping entirely (no re-encode needed)"
                      % (ck_name, len(ck_keys)), flush=True)
                continue

            print("\n" + "#" * 72 + "\n# " + ck_name + "\n" + "#" * 72, flush=True)
            model = load_model(ck, ck_cfg)
            embed_cache = {}
            for p in pieces:
                try:
                    pd_ = load_piece(p)
                    ids, lookup = ordered_notes(pd_)
                    if len(ids) < 10:
                        continue
                    S = raw_embedding_sim(model, pd_, ids)
                    if S is None:
                        print("  (no embed matrix for %s -- graph unusable)" % p, flush=True)
                        continue
                    embed_cache[p] = (ids, lookup, true_patterns_for_mir_eval(pd_, p), S)
                except Exception as e:
                    print("  !!! %s [embed prep]: %s: %s" % (p, type(e).__name__, e), flush=True)
            del model

            for pctl in EMBED_PCTLS:
                for gap in EMBED_GAPS:
                    for ms in EMBED_MINSCORES:
                        key = "%s|embed|pctl%g|gap%.2f|min%g" % (ck_name, pctl, gap, ms)
                        if key in results:
                            print("  %-36s (already done, skipping)" % key, flush=True)
                            continue
                        acc, npat = [], []
                        t0 = time.time()
                        for p, (ids, lookup, ref, S_raw) in embed_cache.items():
                            try:
                                S = centre_embedding_sim(S_raw, pctl)
                                al = smith_waterman(S, gap=gap, min_score=ms,
                                                    max_alignments=MAX_ALIGN, mask_band=MASK_BAND)
                                est = alignments_to_patterns(al, ids, lookup)
                                npat.append(len(est))
                                s_ = score(ref, est)
                                if s_:
                                    acc.append(s_)
                            except Exception as e:
                                print("  !!! %s [%s]: %s: %s" % (p, key, type(e).__name__, e), flush=True)
                        if acc:
                            a = np.mean(acc, axis=0)
                            nz = sum(1 for x in acc if x[1] > 0)
                            results[key] = dict(est=a[0], occ=a[1], tl=a[2],
                                                est_p=a[3], est_r=a[4], occ_p=a[5], occ_r=a[6],
                                                tl_p=a[7], tl_r=a[8], nonzero=nz,
                                                n=len(acc), mean_patterns=float(np.mean(npat)))
                            checkpoint_results()
                            print("  %-36s Est=%.3f(P=%.3f R=%.3f) Occ=%.3f(P=%.3f R=%.3f) 3L=%.3f(P=%.3f R=%.3f)"
                                  "  Occ>0 %d/%d  pats=%.0f  (%.0fs)"
                                  % (key, a[0], a[3], a[4], a[1], a[5], a[6], a[2], a[7], a[8],
                                     nz, len(acc), np.mean(npat), time.time() - t0), flush=True)

    print("\n" + "=" * 90)
    print("SUMMARY  (ours 5-note: Est 0.776 Occ 0.344 3L 0.354 24/26 | diag best (v25) 0.250 | VMO 0.136)")
    print("=" * 90)
    print("%-36s %6s %6s %6s %6s %6s %6s %6s %6s %6s %8s %6s" %
          ("config", "Est-P", "Est-R", "Est-F", "Occ-P", "Occ-R", "Occ-F", "3L-P", "3L-R", "3L-F", "Occ>0", "pats"))
    for k in sorted(results, key=lambda x: -results[x]["occ"])[:30]:
        r = results[k]
        nan = float("nan")
        print("%-36s %6.3f %6.3f %6.3f %6.3f %6.3f %6.3f %6.3f %6.3f %6.3f  %3d/%-3d %6.0f"
              % (k, r.get("est_p", nan), r.get("est_r", nan), r["est"],
                 r.get("occ_p", nan), r.get("occ_r", nan), r["occ"],
                 r.get("tl_p", nan), r.get("tl_r", nan), r["tl"],
                 r["nonzero"], r["n"], r["mean_patterns"]))

    checkpoint_results()  # `out` already resolved at the top of main()
    print("\nwrote " + out)


if __name__ == "__main__":
    main()
