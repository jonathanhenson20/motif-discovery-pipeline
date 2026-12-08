#!/usr/bin/env python3
"""
ORACLE BOUNDARIES: is segmentation the bottleneck, or the embeddings?

Same whole-piece encode (spectral_discovery.encode, tismir), same pooled-
embedding cosine (centred), same Otsu + average linkage, same mir_eval
Est/Occ/3L scoring as every other window script. Only the WINDOWS and/or the
GROUPING are swapped for ground truth, one at a time:

  fixed<N>|otsu             CONTROL. Fixed N-note windows, our grouping.
                            (= the normal pipeline, ~0.32 Occ-F at 5 notes.)
  fixed<N>|perfect_groups   Fixed N-note windows, PERFECT grouping: each
                            window gets the label of the annotated occurrence
                            it overlaps most (if >= OR_MIN_FRAC of its notes
                            lie in it), other windows are dropped. Ceiling of
                            fixed windows -- what we'd get if similarity and
                            clustering were flawless.
  true_occ|otsu             Windows = the annotated occurrences themselves
                            (perfect boundaries, no distractor windows), our
                            embeddings + our grouping. "Segmentation solved."
  true_occ|avg_trueK        Same, average linkage cut at the TRUE number of
                            patterns -- separates "embeddings can't tell
                            patterns apart" from "Otsu picks the wrong cut".
  true_occ+fixed<N>|otsu    Annotated occurrences MIXED INTO the fixed
                            windows: the right boundaries are among the
                            candidates, but our similarity must still pick
                            them out of the distractors.
  true_occ|perfect_groups   Sanity check, should be ~1.0.

Reading it:
  true_occ|otsu >> fixed|otsu        -> boundaries are the bottleneck; the
                                        embeddings are good enough once the
                                        boundaries are right.
  true_occ|otsu ~= fixed|otsu        -> embeddings/grouping are the bottleneck.
  fixed|perfect_groups low           -> fixed windows cap the score no matter
                                        how good similarity gets.

Diagnostics per piece: annotated occurrence lengths, fraction of occurrences a
fixed N-note window could even match (Occ-F needs >= 0.75 note overlap, so a
5-note window can only match 4-6-note occurrences), and 1-NN accuracy of the
occurrence embeddings (does each occurrence's nearest other occurrence share
its label?).

Env: SPEC_DATASET (urpattern | bps), SPEC_CKPTS (default tismir here),
OR_WIN_NOTES (default "5,8"), OR_MIN_FRAC (0.6), SPEC_OUT_DIR.
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import os, sys, json, time
from collections import defaultdict
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

# (repo code folders are on sys.path via paths.add_code_paths())
os.environ.setdefault("SPEC_CKPTS", "tismir")

from spectral_discovery import encode, eot_tuple, summarize, CKPTS, DEFAULT_PIECES, DATASET
from urpattern_eval import (
    load_model, load_pool, load_piece, pool_embedding, make_note_count_windows,
    est_occ_thr_metrics, auto_threshold, cluster_windows, load_annotation_occurrences,
)

WIN_NOTES = [int(x) for x in os.environ.get("OR_WIN_NOTES", "5,8").split(",")]
MIN_FRAC = float(os.environ.get("OR_MIN_FRAC", "0.6"))


def snippet(idxs):
    """Minimal window snippet: est_occ_thr_metrics only reads midi_idx."""
    return {"measures": [{"notes": [{"midi_idx": i} for i in sorted(idxs)]}]}


def embed_sim(enc, pool, sets):
    """Pooled embedding per note set, centred + normalized, cosine matrix.
    Returns (kept indices into sets, sim) -- sets with no graph rows dropped."""
    keep, embs = [], []
    for k, s in enumerate(sets):
        rows = [enc["midi_to_row"][i] for i in s if i in enc["midi_to_row"]]
        if rows:
            keep.append(k)
            embs.append(pool_embedding(enc["h"][rows], pool).cpu().numpy())
    if len(embs) < 4:
        return keep, None
    E = np.stack(embs)
    E = E - E.mean(axis=0, keepdims=True)
    nr = np.linalg.norm(E, axis=1, keepdims=True); nr[nr == 0] = 1.0
    E = E / nr
    return keep, E @ E.T


def avg_link_k(sim, k):
    dist = np.clip(1.0 - sim, 0, None)
    np.fill_diagonal(dist, 0)
    return fcluster(linkage(squareform(dist, checks=False), method="average"),
                    t=k, criterion="maxclust")


def perfect_window_labels(win_sets, occs):
    """Label of the occurrence each window overlaps most (>= MIN_FRAC of the
    window's notes), else None. Ties -> higher cardinality score."""
    note_to_occ = defaultdict(list)
    for j, (_, o) in enumerate(occs):
        for i in o:
            note_to_occ[i].append(j)
    labels = []
    for w in win_sets:
        cnt = defaultdict(int)
        for i in w:
            for j in note_to_occ.get(i, ()):
                cnt[j] += 1
        if not cnt:
            labels.append(None); continue
        j = max(cnt, key=lambda j: (cnt[j], cnt[j] / max(len(w), len(occs[j][1]))))
        labels.append(occs[j][0] if cnt[j] / len(w) >= MIN_FRAC else None)
    return labels


def run_piece(p, piece_dict, enc, pool):
    out, diag = {}, {}

    def add(key, sets, labels):
        if len(set(labels)) < 1:
            return
        eot = est_occ_thr_metrics(piece_dict, p, [snippet(s) for s in sets], list(labels))
        if eot is not None:
            out[key] = (*eot_tuple(eot), len(set(labels)))

    occs = [(lab, set(o)) for lab, o in load_annotation_occurrences(p) if o]
    occ_sets = [o for _, o in occs]
    occ_labs = [lab for lab, _ in occs]
    true_k = len(set(occ_labs))
    lens = np.array([len(o) for o in occ_sets])
    diag.update(n_occ=len(occs), n_true_patterns=true_k,
                occ_len_mean=float(lens.mean()), occ_len_median=float(np.median(lens)))

    # --- perfect boundaries, our embeddings ---
    keep, S = embed_sim(enc, pool, occ_sets)
    if S is not None:
        sets_k = [occ_sets[k] for k in keep]
        labs_k = np.array([occ_labs[k] for k in keep])
        add("true_occ|otsu", sets_k, cluster_windows(S, auto_threshold(S)))
        add("true_occ|avg_trueK", sets_k, avg_link_k(S, min(true_k, len(keep) - 1)))
        add("true_occ|perfect_groups", sets_k, labs_k)
        S2 = S.copy(); np.fill_diagonal(S2, -np.inf)
        diag["occ_1nn_acc"] = float((labs_k[S2.argmax(axis=1)] == labs_k).mean())

    # --- fixed windows ---
    for N in WIN_NOTES:
        win_sets = [{n["midi_idx"] for m in s["measures"] for n in m["notes"]}
                    for _, s in make_note_count_windows(enc["concat"], n_notes=N)]
        lo, hi = 0.75 * N, N / 0.75
        diag[f"frac_occ_matchable_{N}note"] = float(((lens >= lo) & (lens <= hi)).mean())

        keep, S = embed_sim(enc, pool, win_sets)
        if S is None:
            continue
        sets_k = [win_sets[k] for k in keep]
        add(f"fixed{N}|otsu", sets_k, cluster_windows(S, auto_threshold(S)))

        pl = perfect_window_labels(sets_k, occs)
        lab_sets = [(s, l) for s, l in zip(sets_k, pl) if l is not None]
        diag[f"frac_windows_in_occ_{N}note"] = len(lab_sets) / len(sets_k)
        if lab_sets:
            add(f"fixed{N}|perfect_groups", [s for s, _ in lab_sets], [l for _, l in lab_sets])

        mixed = occ_sets + win_sets
        keep, S = embed_sim(enc, pool, mixed)
        if S is not None:
            add(f"true_occ+fixed{N}|otsu", [mixed[k] for k in keep], cluster_windows(S, auto_threshold(S)))
    return out, diag


def main():
    pieces = sys.argv[1:] or DEFAULT_PIECES
    results, diags = {}, {}
    for ck_name, ck, ck_cfg in CKPTS:
        print(f"\n{'#'*72}\n# {ck_name}  dataset={DATASET}  windows={WIN_NOTES}\n{'#'*72}", flush=True)
        model = load_model(ck, ck_cfg)
        pool = load_pool(ck)
        per_cfg = defaultdict(dict)
        dd = {}
        for p in pieces:
            t0 = time.time()
            try:
                piece_dict = load_piece(p)
                enc = encode(model, pool, piece_dict)
                if enc is None:
                    print(f"    skip {p}: no usable graph", flush=True); continue
                out, diag = run_piece(p, piece_dict, enc, pool)
                for k, v in out.items():
                    per_cfg[f"{ck_name}|{k}"][p] = v
                dd[p] = diag
                occ = {k: v[1] for k, v in out.items()}
                print(f"  {p:28s} occ={diag['n_occ']:4d} len={diag['occ_len_median']:4.0f}  "
                      + "  ".join(f"{k}={v:.2f}" for k, v in sorted(occ.items()))
                      + f"  ({time.time()-t0:.0f}s)", flush=True)
            except Exception as e:
                print(f"    !!! {p}: {type(e).__name__}: {e}", flush=True)
        del model
        diags[ck_name] = dd
        for key, pp in per_cfg.items():
            r = summarize(pp)
            r["per_piece_occ"] = {p: v[1] for p, v in pp.items()}
            results[key] = r

    print(f"\n{'='*100}\nSUMMARY  dataset={DATASET}  ('fixed<N>|otsu' = normal pipeline control)\n{'='*100}")
    print(f"{'config':40s} {'Est-F':>6} {'Occ-P':>6} {'Occ-R':>6} {'Occ-F':>6} {'Occ-med':>7} "
          f"{'3L-F':>6} {'Occ>0':>7} {'clus':>5}")
    for k, r in sorted(results.items(), key=lambda kv: -kv[1]["occ_f"]):
        print(f"{k:40s} {r['est_f']:6.3f} {r['occ_p']:6.3f} {r['occ_r']:6.3f} {r['occ_f']:6.3f} "
              f"{r['occ_median']:7.3f} {r['tl_f']:6.3f} {r['nonzero']:3d}/{r['n']:<3d} {r['n_patterns']:5.1f}")
    for ck_name, dd in diags.items():
        keys = sorted({k for d in dd.values() for k in d})
        print(f"\ndiag {ck_name} (mean over pieces):")
        for k in keys:
            v = [d[k] for d in dd.values() if k in d]
            print(f"  {k:30s} {np.mean(v):8.3f}")

    out_dir = os.environ.get("SPEC_OUT_DIR", os.getcwd())
    json.dump(results, open(os.path.join(out_dir, "oracle_boundaries.json"), "w"), indent=2)
    json.dump(diags, open(os.path.join(out_dir, "oracle_boundaries_diag.json"), "w"), indent=2)
    print(f"\nwrote {out_dir}/oracle_boundaries.json (+ _diag.json)")


if __name__ == "__main__":
    main()
