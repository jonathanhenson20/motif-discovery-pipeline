#!/usr/bin/env python3
"""
GRAPH SIMILARITY between windows, as a replacement for pooled-embedding cosine
in the fixed-window pipeline (run_window_level / spectral_discovery "win"):
same n-note windows, same whole-piece encode, same Otsu + average-linkage
clustering, same mir_eval Est/Occ/3L scoring -- ONLY the window x window
similarity matrix changes. Question: does adding the encoder's edge
connections to the comparison help, without throwing away the node vectors?

Edges = the edges the model's EdgePredictor KEPT (learned top-20%,
`sel_edges` from spectral_discovery.encode). The raw build_graph candidate set
links every same-voice note within 4 bars, so a 5-note window's induced
candidate subgraph is ~complete and carries no information (GS_EDGES=cand
runs it anyway, as a sanity control).

Similarities (each -> Otsu + avg linkage):
  pool                pooled-embedding cosine. THE CONTROL (= run_window_level).
  w                   Wasserstein (OT) between the windows' node-embedding sets,
                      cost 1-cos. FGW at alpha=0 -- "OT, but no structure".
  gw|<scope>          Gromov-Wasserstein (Memoli 2011 / Peyre 2016): structure
                      only -- agreement of within-window hop distances under
                      the best soft node alignment.
  fgw<a>|<scope>      Fused GW (Titouan et al. 2019): (1-a)*feature cost +
                      a*structure cost under ONE shared alignment.
  wl|K<k>|<scope>     Weisfeiler-Lehman subtree kernel (Shervashidze et al.
                      2011). Initial node labels = k-means codebook (K codes)
                      of the note embeddings, so WL sees the representation,
                      discretised; GS_WL_ITERS refinement rounds; normalized
                      histogram dot product.
  netlsd|<scope>      NetLSD heat-trace signature (Tsitsulin et al. 2018) of
                      the normalized Laplacian, structure only; similarity =
                      exp(-L2 / median L2).
  ged<t>|<scope>      Bipartite graph edit distance (Riesen & Bunke 2009):
                      Hungarian node assignment whose cost = node substitution
                      (1-cos of embeddings) + t * |degree difference| (the
                      local-neighbourhood term); node ins/del cost 1, edge
                      ins/del cost t; then the EXACT edit cost of the induced
                      mapping (an upper bound on true GED), / max window size.
  <x>+pool<b>         (1-b)*pool + b*<x>, for wl and netlsd (structure-only /
                      discretised measures blended back with the vectors).
  OT / GED distances -> similarity exp(-d / median off-diagonal d).

Every similarity matrix is clustered two ways (GS_CLUSTER): 'otsu' = Otsu +
average linkage (run_window_level), 'spec' = kNN-20 spectral clustering with
eigengap K (spectral_discovery v2's win setting).

Scopes -- a window's INDUCED selected-edge subgraph is often sparse (most of a
note's kept edges leave a 5-note window), so each structural method also gets
piece-graph context:
  win     induced subgraph on the window's notes only.
  piece   gw/fgw: hop distances between the window's notes measured in the
          WHOLE piece graph (capped at GS_SP_CAP). ged: two window notes are
          adjacent if <= 2 hops apart in the piece graph. wl: WL refinement
          run on the whole piece graph, histogram over the window's notes.
  ego     netlsd: induced subgraph on window notes + their 1-hop neighbours.

Checkpoint / dataset selection reuse spectral_discovery's env vars
(SPEC_CKPTS, SPEC_DATASET, SPEC_BPS_BASE). Own knobs are GS_*, see below.
Per-piece diagnostics: mean selected edges inside a window, fraction of
windows with none.
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import os, sys, json, time, warnings
from collections import defaultdict
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path, dijkstra
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans

# (repo code folders are on sys.path via paths.add_code_paths())
import ot
from joblib import Parallel, delayed

from spectral_discovery import (
    encode, eot_tuple, summarize, CKPTS, DEFAULT_PIECES, DATASET, METRICS,
    knn_affinity, spectral_embedding, spectral_labels, resolve_k,
)
from urpattern_eval import (
    load_model, load_pool, load_piece, pool_embedding, make_note_count_windows,
    est_occ_thr_metrics, auto_threshold, cluster_windows,
)


def _floats(s): return [float(x) for x in s.split(",") if x]
def _ints(s):   return [int(x) for x in s.split(",") if x]


WIN_NOTES  = _ints(os.environ.get("GS_WIN_NOTES", "5"))
EDGES      = os.environ.get("GS_EDGES", "sel")                # sel | cand
METHODS    = os.environ.get("GS_METHODS", "w,gw,fgw,ged,wl,netlsd").split(",")
FGW_ALPHAS = _floats(os.environ.get("GS_FGW_ALPHAS", "0.25,0.5,0.75"))
GED_TAUS   = _floats(os.environ.get("GS_GED_TAUS", "0.25,0.5,1"))   # edge ins/del cost
CLUSTER    = os.environ.get("GS_CLUSTER", "otsu,spec").split(",")
SPEC_KNN, SPEC_KMAX = 20, 60
OT_SCOPES  = os.environ.get("GS_OT_SCOPES", "win,piece").split(",")
WL_KS      = _ints(os.environ.get("GS_WL_KS", "8,32"))
WL_ITERS   = int(os.environ.get("GS_WL_ITERS", "2"))
WL_SCOPES  = os.environ.get("GS_WL_SCOPES", "win,piece").split(",")
LSD_SCOPES = os.environ.get("GS_LSD_SCOPES", "win,ego").split(",")
BLEND      = _floats(os.environ.get("GS_BLEND", "0.25,0.5"))
SP_CAP     = int(os.environ.get("GS_SP_CAP", "4"))
LSD_TS     = np.logspace(-2, 2, 250)
N_JOBS     = int(os.environ.get("GS_NJOBS", os.environ.get("SLURM_CPUS_PER_TASK", "1")))


# ---------------------------------------------------------------- windows

def windows(enc, pool, n_notes):
    """Same windows / pooling / centring as spectral_discovery.windows_and_sim,
    but also keeps each window's graph rows. -> (snippets, rows_list, pool_sim)"""
    snippets, rows_list, embs = [], [], []
    for _, snippet in make_note_count_windows(enc["concat"], n_notes=n_notes):
        rows = list(dict.fromkeys(enc["midi_to_row"][n["midi_idx"]] for m in snippet["measures"]
                                  for n in m["notes"] if n["midi_idx"] in enc["midi_to_row"]))
        if not rows:
            continue
        snippets.append(snippet)
        rows_list.append(rows)
        embs.append(pool_embedding(enc["h"][rows], pool).cpu().numpy())
    if len(embs) < 4:
        return None, None, None
    E = np.stack(embs)
    E = E - E.mean(axis=0, keepdims=True)
    nr = np.linalg.norm(E, axis=1, keepdims=True); nr[nr == 0] = 1.0
    E = E / nr
    return snippets, rows_list, E @ E.T


def adjacency(edges, n):
    """Undirected, unweighted, no self-loops."""
    src, dst = edges
    keep = src != dst
    A = sp.coo_matrix((np.ones(keep.sum()), (src[keep], dst[keep])), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(np.float64)
    return A


def dist_to_sim(D):
    off = D[~np.eye(len(D), dtype=bool)]
    med = float(np.median(off)) if off.size else 1.0
    S = np.exp(-D / max(med, 1e-12))
    np.fill_diagonal(S, 1.0)
    return S


# ---------------------------------------------------------------- GW / FGW

def structure_matrix(A, rows, scope):
    """Hop distances between the window's notes, capped at SP_CAP, scaled to
    [0,1]. scope 'win' = within the induced subgraph, 'piece' = in the whole
    piece graph (paths may leave the window)."""
    if scope == "win":
        D = shortest_path(A[rows][:, rows], unweighted=True, directed=False)
    else:
        D = dijkstra(A, unweighted=True, directed=False, indices=rows,
                     limit=SP_CAP)[:, rows]
    D[~np.isfinite(D)] = SP_CAP
    return np.minimum(D, SP_CAP) / SP_CAP


def ged_cost(Ai, Aj, M, tau_e, tau_n=1.0):
    """Bipartite GED (Riesen & Bunke 2009) between two small unlabeled-edge
    graphs with node cost matrix M. LSAP over the (ni+nj)^2 substitution /
    deletion / insertion matrix, local edge cost = tau_e * |deg diff| / 2 (each
    edge is seen from both ends), then the exact cost of the edit path that
    node mapping induces. Normalized by max(ni, nj)."""
    ni, nj = len(Ai), len(Aj)
    di, dj = Ai.sum(axis=1), Aj.sum(axis=1)
    C = np.full((ni + nj, ni + nj), 1e9)
    C[:ni, :nj] = M + tau_e * np.abs(di[:, None] - dj[None, :]) / 2
    C[ni:, nj:] = 0.0
    C[np.arange(ni), nj + np.arange(ni)] = tau_n + tau_e * di / 2       # delete i
    C[ni + np.arange(nj), np.arange(nj)] = tau_n + tau_e * dj / 2       # insert j
    r, c = linear_sum_assignment(C)
    sub = (r < ni) & (c < nj)
    f = np.full(ni, -1); f[r[sub]] = c[sub]
    n_del_ins = (ni - int(sub.sum())) + (nj - int(sub.sum()))
    eA, eB = Ai.sum(), Aj.sum()

    def path_cost(f):
        mi = np.flatnonzero(f >= 0)
        Ai_m, Aj_m = Ai[np.ix_(mi, mi)], Aj[np.ix_(f[mi], f[mi])]
        edge_ops = (np.abs(Ai_m - Aj_m).sum()                       # mapped pairs that disagree
                    + (eA - Ai_m.sum()) + (eB - Aj_m.sum())) / 2      # edges at deleted/inserted nodes
        return M[mi, f[mi]].sum() + tau_n * n_del_ins + tau_e * edge_ops

    # greedy swap refinement (Riesen et al.'s BP-GED + swap): the LSAP only
    # sees degrees, so try exchanging the targets of every mapped pair
    best = path_cost(f)
    mapped = np.flatnonzero(f >= 0)
    improved = True
    while improved:
        improved = False
        for x in range(len(mapped)):
            for y in range(x + 1, len(mapped)):
                a, b = mapped[x], mapped[y]
                f[a], f[b] = f[b], f[a]
                cst = path_cost(f)
                if cst < best - 1e-12:
                    best, improved = cst, True
                else:
                    f[a], f[b] = f[b], f[a]
    return float(best) / max(ni, nj)


def _ot_block(I, rows_list, X, Cs, As, jobs):
    """Distances for window rows I (vs every j > i). jobs: [(key, scope, kind,
    param)], kind in w (exact OT on features) | gw | fgw (param=alpha) | ged
    (param=edge cost)."""
    warnings.filterwarnings("ignore")
    W = len(rows_list)
    out = {job[0]: [] for job in jobs}
    for i in I:
        Xi, ni = X[rows_list[i]], len(rows_list[i])
        p = np.full(ni, 1.0 / ni)
        res = {job[0]: np.zeros(W) for job in jobs}
        for j in range(i + 1, W):
            nj = len(rows_list[j])
            q = np.full(nj, 1.0 / nj)
            M = np.clip(1.0 - Xi @ X[rows_list[j]].T, 0.0, None)
            for key, scope, kind, a in jobs:
                if kind == "w":
                    d = ot.emd2(p, q, M)
                elif kind == "gw":
                    d = ot.gromov.gromov_wasserstein2(Cs[scope][i], Cs[scope][j], p, q,
                                                      symmetric=True)
                elif kind == "fgw":
                    d = ot.gromov.fused_gromov_wasserstein2(M, Cs[scope][i], Cs[scope][j], p, q,
                                                            alpha=a, symmetric=True)
                else:
                    d = ged_cost(As[scope][i], As[scope][j], M, a)
                res[key][j] = float(d)
        for key in res:
            out[key].append((i, res[key]))
    return out


def ot_sims(rows_list, X, A):
    jobs = []
    if "w" in METHODS:
        jobs.append(("w", None, "w", 0.0))
    for scope in OT_SCOPES:
        if "gw" in METHODS:
            jobs.append((f"gw|{scope}", scope, "gw", 1.0))
        if "fgw" in METHODS:
            jobs += [(f"fgw{a:g}|{scope}", scope, "fgw", a) for a in FGW_ALPHAS]
        if "ged" in METHODS:
            jobs += [(f"ged{t:g}|{scope}", scope, "ged", t) for t in GED_TAUS]
    if not jobs:
        return {}
    Cs = {scope: [structure_matrix(A, r, scope) for r in rows_list]
          for scope in {job[1] for job in jobs if job[1]}}
    # GED adjacency from the same hop distances: win = direct edges inside the
    # window, piece = within 2 hops in the whole piece graph
    hops = {"win": 1, "piece": 2}
    As = {scope: [((C > 0) & (C <= hops[scope] / SP_CAP + 1e-9)).astype(float) for C in Cs[scope]]
          for scope in Cs}
    W = len(rows_list)
    n_chunks = max(1, N_JOBS * 4)
    chunks = [list(range(c, W, n_chunks)) for c in range(n_chunks)]   # interleaved: balances i<j work
    parts = Parallel(n_jobs=N_JOBS)(delayed(_ot_block)(I, rows_list, X, Cs, As, jobs)
                                    for I in chunks if I)
    sims = {}
    for key, *_ in jobs:
        D = np.zeros((W, W))
        for part in parts:
            for i, row in part[key]:
                D[i] = row
        D = np.triu(D, 1); D = D + D.T
        sims[key] = dist_to_sim(D)
    return sims


# ---------------------------------------------------------------- WL kernel

def wl_sims(rows_list, X, A, K, scope):
    """Shervashidze WL subtree kernel, codebook initial labels."""
    n = X.shape[0]
    init = KMeans(n_clusters=min(K, n), n_init=4, random_state=0).fit_predict(X)
    label_map, feats = {}, [defaultdict(int) for _ in rows_list]

    def relabel(lab, nbrs):
        return [label_map.setdefault((lab[v], tuple(sorted(lab[u] for u in nbrs[v]))), len(label_map))
                for v in range(len(lab))]

    if scope == "piece":
        nbrs = [A.indices[A.indptr[v]:A.indptr[v + 1]] for v in range(n)]
        labs = [list(init)]
        for _ in range(WL_ITERS):
            labs.append(relabel(labs[-1], nbrs))
        for w, rows in enumerate(rows_list):
            for it, lab in enumerate(labs):
                for r in rows:
                    feats[w][(it, lab[r])] += 1
    else:
        for w, rows in enumerate(rows_list):
            sub = A[rows][:, rows].tocsr()
            nbrs = [sub.indices[sub.indptr[v]:sub.indptr[v + 1]] for v in range(len(rows))]
            lab = [int(init[r]) for r in rows]
            for it in range(WL_ITERS + 1):
                for l in lab:
                    feats[w][(it, l)] += 1
                if it < WL_ITERS:
                    lab = relabel(lab, nbrs)
    keys = {k: c for c, k in enumerate({k for f in feats for k in f})}
    F = np.zeros((len(rows_list), len(keys)))
    for w, f in enumerate(feats):
        for k, v in f.items():
            F[w, keys[k]] = v
    F /= np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)
    return F @ F.T


# ---------------------------------------------------------------- NetLSD

def heat_trace(Asub):
    n = Asub.shape[0]
    d = np.asarray(Asub.sum(axis=1)).ravel()
    dm = np.where(d > 0, 1.0 / np.sqrt(np.maximum(d, 1e-12)), 0.0)
    L = np.diag((d > 0).astype(float)) - dm[:, None] * Asub * dm[None, :]
    lam = np.linalg.eigvalsh(L)
    return np.exp(-np.outer(LSD_TS, lam)).sum(axis=1) / n      # 'empty' normalization


def netlsd_sims(rows_list, A, scope):
    sigs = []
    for rows in rows_list:
        nodes = rows
        if scope == "ego":
            nodes = sorted(set(rows) | set(A[rows].indices.tolist()))
        sigs.append(heat_trace(A[nodes][:, nodes].toarray()))
    S = np.stack(sigs)
    sq = (S ** 2).sum(axis=1)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * S @ S.T, 0))
    return dist_to_sim(D)


# ---------------------------------------------------------------- driver

def all_sims(enc, pool, n_notes):
    snippets, rows_list, pool_sim = windows(enc, pool, n_notes)
    if pool_sim is None:
        return None, None, None
    h = enc["h"].cpu().numpy()
    X = h - h.mean(axis=0, keepdims=True)
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    A = adjacency(enc[f"{EDGES}_edges"], len(X))

    inner = np.array([A[r][:, r].nnz / 2 for r in rows_list])
    diag = dict(n_windows=len(rows_list), mean_edges_in_window=float(inner.mean()),
                frac_windows_no_edges=float((inner == 0).mean()),
                mean_degree=float(A.nnz / len(X)))

    sims = {"pool": pool_sim}
    sims.update(ot_sims(rows_list, X, A))
    if "wl" in METHODS:
        for K in WL_KS:
            for scope in WL_SCOPES:
                sims[f"wl|K{K}|{scope}"] = wl_sims(rows_list, X, A, K, scope)
    if "netlsd" in METHODS:
        for scope in LSD_SCOPES:
            sims[f"netlsd|{scope}"] = netlsd_sims(rows_list, A, scope)
    for key in [k for k in sims if k.startswith(("wl|", "netlsd|"))]:
        for b in BLEND:
            sims[f"{key}+pool{b:g}"] = (1 - b) * pool_sim + b * sims[key]
    return snippets, sims, diag


def main():
    pieces = sys.argv[1:] or DEFAULT_PIECES
    results, diags = {}, defaultdict(dict)
    for ck_name, ck, ck_cfg in CKPTS:
        print(f"\n{'#'*72}\n# {ck_name}  edges={EDGES}  methods={METHODS}  n_jobs={N_JOBS}\n{'#'*72}", flush=True)
        model = load_model(ck, ck_cfg)
        pool = load_pool(ck)
        per_cfg = defaultdict(dict)
        for p in pieces:
            t0 = time.time()
            try:
                piece_dict = load_piece(p)
                enc = encode(model, pool, piece_dict)
                if enc is None:
                    print(f"    skip {p}: no usable graph", flush=True); continue
                for n_notes in WIN_NOTES:
                    snippets, sims, diag = all_sims(enc, pool, n_notes)
                    if sims is None:
                        continue
                    diags[f"{ck_name}|{n_notes}note"][p] = diag
                    for key, S in sims.items():
                        for cl in CLUSTER:
                            if cl == "otsu":
                                labels = cluster_windows(S, auto_threshold(S))
                            else:
                                evals, evecs = spectral_embedding(knn_affinity(S, SPEC_KNN), SPEC_KMAX + 1)
                                labels = spectral_labels(evals, evecs,
                                                         resolve_k("eig", evals, SPEC_KMAX, len(S)))
                            eot = est_occ_thr_metrics(piece_dict, p, snippets, labels)
                            if eot is not None:
                                per_cfg[f"{ck_name}|{n_notes}note|{key}|{cl}"][p] = \
                                    (*eot_tuple(eot), len(set(labels)))
                    print(f"  {p:32s} {n_notes}note W={diag['n_windows']:4d} "
                          f"edges/win={diag['mean_edges_in_window']:.2f} "
                          f"no-edge={diag['frac_windows_no_edges']:.2f} ({time.time()-t0:.0f}s)", flush=True)
            except Exception as e:
                print(f"    !!! {p}: {type(e).__name__}: {e}", flush=True)
        del model
        for key, pp in per_cfg.items():
            r = summarize(pp)
            r["per_piece_occ"] = {p: v[1] for p, v in pp.items()}
            results[key] = r

    print(f"\n{'='*104}\nSUMMARY  dataset={DATASET}  edges={EDGES}  (last field = clustering; "
          f"'pool|otsu' = control)\n{'='*104}")
    print(f"{'config':44s} {'Est-P':>6} {'Est-R':>6} {'Est-F':>6} {'Occ-P':>6} {'Occ-R':>6} "
          f"{'Occ-F':>6} {'3L-F':>6} {'Occ>0':>7} {'clus':>5}")
    for k, r in sorted(results.items(), key=lambda kv: -kv[1]["occ_f"]):
        print(f"{k:44s} {r['est_p']:6.3f} {r['est_r']:6.3f} {r['est_f']:6.3f} {r['occ_p']:6.3f} "
              f"{r['occ_r']:6.3f} {r['occ_f']:6.3f} {r['tl_f']:6.3f} "
              f"{r['nonzero']:3d}/{r['n']:<3d} {r['n_patterns']:5.1f}")
    for k, d in diags.items():
        v = np.array([[x["mean_edges_in_window"], x["frac_windows_no_edges"], x["mean_degree"]]
                      for x in d.values()])
        print(f"diag {k}: edges/window {v[:,0].mean():.2f}  windows w/o edges {v[:,1].mean():.2f}  "
              f"mean degree {v[:,2].mean():.2f}")

    out_dir = os.environ.get("SPEC_OUT_DIR", os.getcwd())
    json.dump(results, open(os.path.join(out_dir, "graph_similarity.json"), "w"), indent=2)
    json.dump(diags, open(os.path.join(out_dir, "graph_similarity_diag.json"), "w"), indent=2)
    print(f"\nwrote {out_dir}/graph_similarity.json (+ _diag.json)")


if __name__ == "__main__":
    main()
