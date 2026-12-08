#!/usr/bin/env python3
"""
Two follow-ups to oracle_boundaries.py (12/01), which showed segmentation is
the bottleneck: with the annotated occurrences as windows, our embeddings +
Otsu reach Occ-F 0.73 (URPattern) / 0.63 (BPS) vs 0.32 / 0.13 with fixed
5-note windows. Same encode / pooled cosine / Otsu / mir_eval as there.

PART A -- NEAR-MISS ORACLE ("does our similarity prefer the exact extent?")
  For every annotated occurrence, build near-miss variants in the voice's note
  sequence: shifted by +-1 / +-2 notes, trimmed by 1 note at either end,
  extended by 1 note at either end. Then:
    nm|exact_beats_<kind>   fraction of occurrences whose best similarity to a
                            same-label partner is HIGHER for the exact
                            occurrence than for its best variant of that kind
    true_occ|otsu           control (= oracle_boundaries)
    true_occ+nearmiss|otsu  true occurrences + all their variants, Otsu.
                            If this stays near true_occ|otsu, near-misses are
                            not a problem and a candidate pool can work.
  Length-bias diagnostic (does the model group by NOTE COUNT?): mean cosine of
  occurrence pairs split by same/different motif x same/different length, and
  how often an occurrence's nearest neighbour has the same length vs chance.

PART B -- CANDIDATE POOL + SELECTION ("select, don't segment")
  Candidates: every span of L consecutive notes within one voice, for L in
  NM_POOL_LENS, stride 1. Embedding = mean of the span's node vectors
  (running sums), centred + normalized over the piece's candidates.
  "Repeats well": for each candidate, its most similar candidates that do NOT
  overlap it (and, for m=2, not each other) -- score_m1 = best such cosine,
  score_m2 = mean of the best two. A span scores high if the same material
  recurs elsewhere in the piece.
  Selection: keep candidates above a score percentile (ranked within each
  length -- 'perlen', so long and short spans compete fairly -- or globally),
  then greedy non-maximum suppression: highest score first, drop anything
  sharing a note with an already-kept span. Kept spans -> Otsu + average
  linkage -> patterns; optionally drop single-occurrence patterns.
  Key: pool|m<1|2>|<perlen|global>|p<pct>|<keep1|drop1>. No labels used.
  Control: fixed5|otsu in the same run.

Env: SPEC_DATASET (urpattern|bps), SPEC_CKPTS (tismir), NM_POOL_LENS
("3,4,5,6,7,8,10,12"), NM_PCTS ("50,75,90"), NM_KNN (256), NM_THREADS,
NM_PARTS ("A,B"), SPEC_OUT_DIR.
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import os, sys, json, time
from collections import defaultdict
import numpy as np

# (repo code folders are on sys.path via paths.add_code_paths())
os.environ.setdefault("SPEC_CKPTS", "tismir")

import torch
from spectral_discovery import encode, eot_tuple, summarize, CKPTS, DEFAULT_PIECES, DATASET
from urpattern_eval import (
    load_model, load_pool, load_piece, make_note_count_windows,
    est_occ_thr_metrics, auto_threshold, cluster_windows, load_annotation_occurrences,
)
from oracle_boundaries import snippet, embed_sim

torch.set_num_threads(int(os.environ.get("NM_THREADS", "1")))  # spectral_discovery pins it to 1
POOL_LENS = [int(x) for x in os.environ.get("NM_POOL_LENS", "3,4,5,6,7,8,10,12").split(",")]
PCTS = [float(x) for x in os.environ.get("NM_PCTS", "50,75,90").split(",")]
KNN = int(os.environ.get("NM_KNN", "256"))
PARTS = os.environ.get("NM_PARTS", "A,B").split(",")
SKYLINE = [bool(int(x)) for x in os.environ.get("NM_SKYLINE", "0,1").split(",")]
VARIANT_KINDS = ("shift1", "shift2", "trim", "extend")


def score_into(out, key, piece_dict, p, sets, labels):
    if len(sets) == 0:
        return
    eot = est_occ_thr_metrics(piece_dict, p, [snippet(s) for s in sets], list(labels))
    if eot is not None:
        out[key] = (*eot_tuple(eot), len(set(labels)))


# ------------------------------------------------------------------ part A
def variants(P, part_of, n):
    """P: sorted positions (concatenated order) of one occurrence -> {kind: [position lists]}"""
    same = lambda Q: all(0 <= q < n for q in Q) and all(part_of[q] == part_of[p] for q, p in zip(Q, P))
    out = defaultdict(list)
    for k, kind in ((1, "shift1"), (-1, "shift1"), (2, "shift2"), (-2, "shift2")):
        Q = [p + k for p in P]
        if same(Q):
            out[kind].append(Q)
    if len(P) >= 3:
        out["trim"] += [P[1:], P[:-1]]
    for new, nb, Q in ((P[0] - 1, P[0], [P[0] - 1] + P), (P[-1] + 1, P[-1], P + [P[-1] + 1])):
        if 0 <= new < n and part_of[new] == part_of[nb]:
            out["extend"].append(Q)
    return out


def part_a(p, piece_dict, enc, pool, out, diag):
    ids, part_of = enc["ids"], enc["part_of"]
    n = len(ids)
    pos_of = {m: t for t, m in enumerate(ids)}
    occs = []
    for lab, o in load_annotation_occurrences(p):
        P = sorted(pos_of[i] for i in o if i in pos_of)
        if len(P) >= 2:
            occs.append((lab, set(o), P))
    if len(occs) < 4:
        return
    labs = np.array([l for l, _, _ in occs])
    lens = np.array([len(P) for _, _, P in occs])
    true_sets = [s for _, s, _ in occs]

    var_sets, var_owner, var_kind = [], [], []
    for i, (_, _, P) in enumerate(occs):
        for kind, Qs in variants(P, part_of, n).items():
            for Q in Qs:
                var_sets.append({ids[q] for q in Q}); var_owner.append(i); var_kind.append(kind)
    var_owner, var_kind = np.array(var_owner), np.array(var_kind)

    # one embedding space for true + variants (centred over both), as in the mixed clustering
    allsets = true_sets + var_sets
    keep, S = embed_sim(enc, pool, allsets)
    if S is None or len(keep) != len(allsets):
        # every set has >= 2 encoded notes by construction; bail out loudly if not
        print(f"    {p}: {len(allsets) - len(keep)} sets without graph rows, part A skipped", flush=True)
        return
    T = len(true_sets)
    St = S[:T, :T]
    same_lab = labs[:, None] == labs[None, :]
    np.fill_diagonal(same_lab, False)

    # exact vs near-miss, per occurrence with >= 1 same-label partner
    has_partner = same_lab.any(axis=1)
    best_true = np.where(same_lab, St, -np.inf).max(axis=1)
    for kind in VARIANT_KINDS:
        wins, margins = [], []
        for i in np.where(has_partner)[0]:
            vi = np.where((var_owner == i) & (var_kind == kind))[0]
            if not len(vi):
                continue
            best_var = np.where(same_lab[i][None, :], S[T + vi][:, :T], -np.inf).max()
            wins.append(best_true[i] > best_var); margins.append(best_true[i] - best_var)
        if wins:
            diag[f"exact_beats_{kind}"] = float(np.mean(wins))
            diag[f"margin_{kind}"] = float(np.mean(margins))

    # length bias
    iu = np.triu_indices(T, 1)
    sl = (labs[:, None] == labs[None, :])[iu]
    eq = (lens[:, None] == lens[None, :])[iu]
    v = St[iu]
    for name, mask in (("sim_samemotif_samelen", sl & eq), ("sim_samemotif_difflen", sl & ~eq),
                       ("sim_diffmotif_samelen", ~sl & eq), ("sim_diffmotif_difflen", ~sl & ~eq)):
        if mask.any():
            diag[name] = float(v[mask].mean())
    S2 = St.copy(); np.fill_diagonal(S2, -np.inf)
    nn = S2.argmax(axis=1)
    diag["nn_same_len"] = float((lens[nn] == lens).mean())
    diag["nn_same_len_chance"] = float(((lens[:, None] == lens[None, :]).sum(1) - 1).mean() / (T - 1))
    diag["nn_same_motif"] = float((labs[nn] == labs).mean())
    diag["n_variants_per_occ"] = len(var_sets) / T

    # clustering: control and with near-misses mixed in
    _, Sc = embed_sim(enc, pool, true_sets)
    score_into(out, "true_occ|otsu", piece_dict, p, true_sets, cluster_windows(Sc, auto_threshold(Sc)))
    score_into(out, "true_occ+nearmiss|otsu", piece_dict, p, allsets, cluster_windows(S, auto_threshold(S)))


# ------------------------------------------------------------------ part B
def candidate_embeddings(enc, pool, skyline=False):
    """skyline=True: candidates run over the top note at each onset of each
    voice only (chord tones below it skipped). On BPS, 97% of annotated motif
    notes are skyline notes and the contiguous-span ceiling rises from 52% to
    76% of occurrences; on URPattern it is ~unchanged (90% -> 89%).
    Returns the note sequence (midi ids) the spans index into."""
    ids, part_of, h = enc["ids"], enc["part_of"], enc["h"]
    if skyline:
        on = lambda m: round(enc["lookup"][m][0], 4)
        top = defaultdict(lambda: -1e9)
        for m, pt in zip(ids, part_of):
            top[(on(m), pt)] = max(top[(on(m), pt)], enc["lookup"][m][1])
        keep = [t for t, (m, pt) in enumerate(zip(ids, part_of)) if enc["lookup"][m][1] == top[(on(m), pt)]]
        ids, part_of = [ids[t] for t in keep], [part_of[t] for t in keep]
    rows = [enc["midi_to_row"][m] for m in ids]
    X = h[rows].cpu().numpy().astype(np.float64)
    n = len(ids)
    blocks, s = [], 0
    for t in range(1, n + 1):
        if t == n or part_of[t] != part_of[s]:
            blocks.append((s, t)); s = t
    cs, ce, cb = [], [], []
    for b, (a, z) in enumerate(blocks):
        for L in POOL_LENS:
            for st in range(a, z - L + 1):
                cs.append(st); ce.append(st + L); cb.append(b)
    cs, ce, cb = np.array(cs), np.array(ce), np.array(cb)
    if pool is None:
        C = np.vstack([np.zeros((1, X.shape[1])), np.cumsum(X, axis=0)])
        E = (C[ce] - C[cs]) / (ce - cs)[:, None]
    else:  # attention pooling: no running-sum shortcut
        from urpattern_eval import pool_embedding
        E = np.stack([pool_embedding(h[rows[a:z]], pool).cpu().numpy() for a, z in zip(cs, ce)])
    E = E - E.mean(axis=0, keepdims=True)
    nr = np.linalg.norm(E, axis=1, keepdims=True); nr[nr == 0] = 1.0
    return (E / nr).astype(np.float32), cs, ce, cb, ids


def repeat_scores(E, cs, ce, cb):
    """score_m1 / score_m2 per candidate: best (two) non-overlapping matches."""
    N = len(E)
    k = min(KNN, N - 1)
    Et = torch.from_numpy(E)
    s1 = np.full(N, -1.0, np.float32); s2 = np.full(N, -1.0, np.float32)
    for a in range(0, N, 2048):
        b = min(N, a + 2048)
        sims = Et[a:b] @ Et.T
        val, idx = sims.topk(k + 1, dim=1)
        val, idx = val.numpy(), idx.numpy()
        q = np.arange(a, b)[:, None]
        ov = (cb[idx] == cb[q]) & (cs[idx] < ce[q]) & (cs[q] < ce[idx])      # overlaps the query (incl. itself)
        valid = ~ov
        has1 = valid.any(axis=1)
        f = valid.argmax(axis=1)
        fi = idx[np.arange(len(f)), f]
        ov1 = (cb[idx] == cb[fi][:, None]) & (cs[idx] < ce[fi][:, None]) & (cs[fi][:, None] < ce[idx])
        valid2 = valid & ~ov1
        has2 = valid2.any(axis=1)
        g = valid2.argmax(axis=1)
        v1 = np.where(has1, val[np.arange(len(f)), f], -1.0)
        v2 = np.where(has2, val[np.arange(len(g)), g], -1.0)
        s1[a:b] = v1
        s2[a:b] = (v1 + v2) / 2
    return s1, s2


def nms(order, cs, ce, n_pos):
    """Spans are position ranges in the concatenated order and never cross a
    voice block, so a flat 'taken' mask over positions is an exact overlap test."""
    taken = np.zeros(n_pos, bool)
    kept = []
    for i in order:
        a, z = cs[i], ce[i]
        if not taken[a:z].any():
            taken[a:z] = True
            kept.append(i)
    return kept


def part_b(p, piece_dict, enc, pool, out, diag):
    for sky in SKYLINE:
        pool_variant(p, piece_dict, enc, pool, out, diag, sky)
    fixed_control(p, piece_dict, enc, pool, out, diag)


def pool_variant(p, piece_dict, enc, pool, out, diag, sky):
    prefix = "poolsky" if sky else "pool"
    E, cs, ce, cb, ids = candidate_embeddings(enc, pool, skyline=sky)
    diag[f"{prefix}_n_candidates"] = len(E)
    diag["n_candidates"] = max(diag.get("n_candidates", 0), len(E))
    t0 = time.time()
    s1, s2 = repeat_scores(E, cs, ce, cb)
    diag[f"{prefix}_knn_seconds"] = time.time() - t0
    L = ce - cs
    for m, sc in (("m1", s1), ("m2", s2)):
        # per-length percentile rank vs global percentile rank
        rank_perlen = np.zeros(len(sc))
        for l in np.unique(L):
            ix = np.where(L == l)[0]
            rank_perlen[ix] = sc[ix].argsort().argsort() / max(1, len(ix) - 1) * 100
        rank_global = sc.argsort().argsort() / max(1, len(sc) - 1) * 100
        for rname, rank in (("perlen", rank_perlen), ("global", rank_global)):
            for pct in PCTS:
                cand = np.where(rank >= pct)[0]
                order = cand[np.argsort(-rank[cand], kind="stable")]
                kept = nms(order, cs, ce, len(ids))
                if len(kept) < 4:
                    continue
                sets = [{ids[t] for t in range(cs[i], ce[i])} for i in kept]
                Ek = E[kept]
                Ek = Ek - Ek.mean(axis=0, keepdims=True)
                nr = np.linalg.norm(Ek, axis=1, keepdims=True); nr[nr == 0] = 1.0
                Ek = Ek / nr
                Sk = Ek @ Ek.T
                lab = cluster_windows(Sk, auto_threshold(Sk))
                key = f"{prefix}|{m}|{rname}|p{int(pct)}"
                score_into(out, key + "|keep1", piece_dict, p, sets, lab)
                cnt = defaultdict(int)
                for x in lab:
                    cnt[x] += 1
                multi = [j for j, x in enumerate(lab) if cnt[x] >= 2]
                if multi:
                    score_into(out, key + "|drop1", piece_dict, p, [sets[j] for j in multi], [lab[j] for j in multi])
                diag[f"{key}|n_kept"] = len(kept)
                diag[f"{key}|mean_len"] = float(L[kept].mean())


def fixed_control(p, piece_dict, enc, pool, out, diag):
    """control: the normal fixed 5-note pipeline"""
    win_sets = [{n["midi_idx"] for m_ in s["measures"] for n in m_["notes"]}
                for _, s in make_note_count_windows(enc["concat"], n_notes=5)]
    keep, S = embed_sim(enc, pool, win_sets)
    if S is not None:
        ws = [win_sets[k] for k in keep]
        lab = cluster_windows(S, auto_threshold(S))
        score_into(out, "fixed5|otsu", piece_dict, p, ws, lab)
        grouping_failure(p, ws, lab, diag)


def grouping_failure(p, ws, lab, diag):
    """Where does fixed5|otsu lose the occurrences a 5-note window CAN match?
    For each annotated occurrence, its best window (max |w&o|/max(|w|,|o|)).
    matchable = that score >= 0.75 (mir_eval's threshold). For each true
    pattern with >= 2 matchable occurrences:
      together   fraction of its matchable windows in the pattern's most
                 common cluster (1.0 = all repeats grouped together)
      purity     fraction of that cluster's windows that ARE matchable windows
                 of this pattern (low = drowned in unrelated windows)."""
    note_to_w = defaultdict(list)
    for j, w in enumerate(ws):
        for i in w:
            note_to_w[i].append(j)
    by_lab = defaultdict(list)
    for l, o in load_annotation_occurrences(p):
        cnt = defaultdict(int)
        for i in o:
            for j in note_to_w.get(i, ()):
                cnt[j] += 1
        if not cnt:
            continue
        j = max(cnt, key=lambda j: cnt[j] / max(len(ws[j]), len(o)))
        if cnt[j] / max(len(ws[j]), len(o)) >= 0.75:
            by_lab[l].append(j)
    lab = np.asarray(lab)
    tog, pur = [], []
    for l, js in by_lab.items():
        if len(js) < 2:
            continue
        cl, n_in = np.unique(lab[js], return_counts=True)
        c = cl[n_in.argmax()]
        tog.append(n_in.max() / len(js))
        pur.append(len(set(j for j in js if lab[j] == c)) / (lab == c).sum())
    if tog:
        diag["grp_together"] = float(np.mean(tog))
        diag["grp_purity"] = float(np.mean(pur))
        diag["grp_n_clusters"] = int(len(set(lab.tolist())))


def main():
    pieces = sys.argv[1:] or DEFAULT_PIECES
    results, diags = {}, {}
    for ck_name, ck, ck_cfg in CKPTS:
        print(f"\n{'#'*72}\n# {ck_name} dataset={DATASET} parts={PARTS} lens={POOL_LENS}\n{'#'*72}", flush=True)
        model = load_model(ck, ck_cfg)
        pool = load_pool(ck)
        print(f"pooling: {'mean' if pool is None else 'attention'}", flush=True)
        per_cfg, dd = defaultdict(dict), {}
        for p in pieces:
            t0 = time.time()
            try:
                piece_dict = load_piece(p)
                enc = encode(model, pool, piece_dict)
                if enc is None:
                    print(f"    skip {p}: no usable graph", flush=True); continue
                out, diag = {}, {}
                if "A" in PARTS:
                    part_a(p, piece_dict, enc, pool, out, diag)
                if "B" in PARTS:
                    part_b(p, piece_dict, enc, pool, out, diag)
                for k, v in out.items():
                    per_cfg[f"{ck_name}|{k}"][p] = v
                dd[p] = diag
                show = {k: v[1] for k, v in out.items() if k in ("fixed5|otsu", "true_occ|otsu", "true_occ+nearmiss|otsu")}
                best = max(((k, v[1]) for k, v in out.items() if k.startswith("pool")), key=lambda kv: kv[1], default=None)
                print(f"  {p:28s} " + "  ".join(f"{k}={v:.2f}" for k, v in show.items())
                      + (f"  best-pool {best[0]}={best[1]:.2f}" if best else "")
                      + f"  exact>shift1={diag.get('exact_beats_shift1', float('nan')):.2f}"
                      + f"  cands={diag.get('n_candidates', 0)} ({time.time()-t0:.0f}s)", flush=True)
            except Exception as e:
                import traceback; traceback.print_exc()
                print(f"    !!! {p}: {type(e).__name__}: {e}", flush=True)
        del model
        diags[ck_name] = dd
        for key, pp in per_cfg.items():
            r = summarize(pp)
            r["per_piece_occ"] = {p: v[1] for p, v in pp.items()}
            results[key] = r

    print(f"\n{'='*104}\nSUMMARY  dataset={DATASET}  (fixed5|otsu = normal pipeline; true_occ|otsu = oracle)\n{'='*104}")
    print(f"{'config':44s} {'Est-F':>6} {'Occ-P':>6} {'Occ-R':>6} {'Occ-F':>6} {'Occ-med':>7} "
          f"{'3L-F':>6} {'Occ>0':>7} {'pats':>5}")
    for k, r in sorted(results.items(), key=lambda kv: -kv[1]["occ_f"]):
        print(f"{k:44s} {r['est_f']:6.3f} {r['occ_p']:6.3f} {r['occ_r']:6.3f} {r['occ_f']:6.3f} "
              f"{r['occ_median']:7.3f} {r['tl_f']:6.3f} {r['nonzero']:3d}/{r['n']:<3d} {r['n_patterns']:5.1f}")
    for ck_name, dd in diags.items():
        keys = sorted({k for d in dd.values() for k in d if k.count("|") == 0})
        print(f"\ndiag {ck_name} (mean over pieces):")
        for k in keys:
            v = [d[k] for d in dd.values() if k in d]
            print(f"  {k:30s} {np.mean(v):9.3f}")

    out_dir = os.environ.get("SPEC_OUT_DIR", os.getcwd())
    json.dump(results, open(os.path.join(out_dir, "nearmiss_pool.json"), "w"), indent=2)
    json.dump(diags, open(os.path.join(out_dir, "nearmiss_pool_diag.json"), "w"), indent=2)
    print(f"\nwrote {out_dir}/nearmiss_pool.json (+ _diag.json)")


if __name__ == "__main__":
    main()
