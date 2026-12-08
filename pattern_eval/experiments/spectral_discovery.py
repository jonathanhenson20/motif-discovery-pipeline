#!/usr/bin/env python3
"""
SPECTRAL CLUSTERING for pattern discovery, two ways, each scored with real
mir_eval.pattern (Est/Occ/3L) next to a MATCHED baseline computed in the same
run on the same embeddings -- so the comparison never depends on reproducing
a number from an older script exactly.

MODE "win" -- spectral as a drop-in for Otsu + average linkage.
  Same fixed n-note windows as run_window_level (make_note_count_windows on
  the concatenated piece, whole-piece encode, pool_embedding per window,
  centred cosine). Instead of cluster_windows(sim, auto_threshold(sim)),
  build a symmetric kNN affinity on the window similarity matrix and run
  Ng-Jordan-Weiss spectral clustering (normalized-Laplacian eigenvectors ->
  row-normalize -> k-means). K is either fixed or picked by the eigengap.
  Question it answers: is average linkage's chaining (the known 1-note
  collapse, see project_pattern_discovery_1note_default) the bottleneck, or
  is it the window extent? A kNN graph only links each window to its closest
  neighbours, so one bridge pair can't merge two groups the way it can under
  average linkage.
  Control: "otsu" = the existing pipeline, on the identical windows.

MODE "lap" -- Laplacian structural segmentation (McFee & Ellis, "Analyzing
  Song Structure with Spectral Clustering", ISMIR 2014), adapted from audio
  frames to notes. Per-note embeddings in concatenated order (one voice per
  contiguous block, as in dp_boundary_discovery.note_embeddings), then:
    1. lagged similarity S_d[t,u] = mean_{j<d} S[t+j, u+j] (clipped to each
       note's own voice block) -- the cosine of time-delay-stacked features,
       i.e. diagonal smoothing. Motif identity lives in the note SEQUENCE,
       not in any one note, so a lag > 1 is what lets the recurrence graph
       see sequences rather than single notes.
    2. recurrence graph R: mutual kNN on S_d, excluding |t-u| < d (a window
       trivially overlapping itself).
    3. sequence graph D: t <-> t+1 within a voice block, Gaussian weight on
       the feature distance (sigma^2 = median), as in McFee & Ellis.
    4. A = mu*R + (1-mu)*D with McFee & Ellis's degree-balancing mu.
    5. normalized-Laplacian eigenvectors -> row-normalize -> k-means -> one
       label per note.
  Contiguous same-label runs within a voice block are occurrences; all runs
  sharing a label are one pattern (>= MIN_RECURRENCE runs). Runs outside
  [min_len, max_len] are dropped as non-pattern material. Segmentation and
  clustering come out of ONE step -- no separate boundary decision to get
  wrong (the hypothesis from project_window_size_finding), unlike the
  novelty curve / LBDM / DP pipelines.
  Reference: dp_boundary_discovery baseline Occ 0.302 (v27, penalty 0.5,
  minlen 5). Substrate caveat: this script encodes with max_dt=16 (matching
  run_window_level) while dp_boundary_discovery uses build_graph's default.

Checkpoint registry, DP_CKPT_ROOT (laptop bundle layout) and the
PG_HORIZONTAL_WINDOW_MEASURES/PG_VERTICAL_WINDOW edge-window env vars are all
shared with dp_boundary_discovery.py -- see that file.

Numbers to beat (26-piece qualifying set, Occ-F is the only valid metric --
see project_degenerate_baseline_finding):
  fixed 5-note windows, Otsu+avg   Occ 0.344 (headline) / 0.320 (verified v25)
  DP/EM segmentation, best         Occ 0.302 (v27)
  novelty curve, best              Occ 0.197
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import sys, os, re, json, time
from collections import defaultdict
import numpy as np
from scipy.linalg import eigh
from sklearn.cluster import KMeans

# (repo code folders are on sys.path via paths.add_code_paths())
import torch
# same thread-sync overhead fix as every other per-piece eval script here
torch.set_num_threads(int(os.environ.get("SPEC_NUM_THREADS", "1")))
from torch_geometric.data import Batch

from urpattern_eval import (
    load_model, load_pool, load_piece, pool_embedding, _note_lookup,
    true_patterns_for_mir_eval, est_occ_thr_metrics, make_note_count_windows,
    discovered_patterns_for_mir_eval,
    auto_threshold, cluster_windows, DEVICE,
)
from urpattern_eval_concatenated import concatenate_parts, build_graph
from dp_boundary_discovery import (
    _KNOWN, _CKPT_ROOT, TISMIR_CFG, part_blocks, score, segments_to_patterns,
    BG_HORIZONTAL_WINDOW_MEASURES, BG_VERTICAL_WINDOW,
)
from qualifying_pieces import QUALIFYING_26

# weighted_padcrop: weighted note-window sampling + transform_crop padding,
# attention pool (load_pool picks it up). Fine-tuned from tismir, so it shares
# TISMIR_CFG and the default 4/24 edge windows.
_KNOWN = {**_KNOWN, "weighted_padcrop": (
    os.path.join(_CKPT_ROOT, "weighted_padcrop", "backbone_finetuned.ckpt") if _CKPT_ROOT
    else _P.run_path("40songs_weighted_padcrop/backbone_finetuned.ckpt"),
    TISMIR_CFG)}
# 2026-12-08: RL_h10v10 (epoch67-step695000) + its CL variants, for the mentor
# status report. Native edge window is 1 bar / 12 bins (config.yaml); set
# PG_HORIZONTAL_WINDOW_MEASURES=1 PG_VERTICAL_WINDOW=12 to evaluate it there.
# The CL variants were trained with the 4/24 default (pattern_graph.py env
# unset), so 4/24 is their consistent setting.
_RL_CFG = _os.path.join(_P.EVAL_ROOT, "checkpoints/RL_h10v10/config.yaml")
_KNOWN = {**_KNOWN,
    "rl_h10v10": (_os.path.join(_P.EVAL_ROOT, "checkpoints/RL_h10v10/epoch67-step695000-val_loss2.1732.ckpt"), _RL_CFG),
    "rl_h10v10_weighted_padcrop": (_P.run_path("rl_h10v10_weighted_padcrop/backbone_finetuned.ckpt"), _RL_CFG),
    "rl_h10v10_weighted_padcrop_hier": (_P.run_path("rl_h10v10_weighted_padcrop_hier/backbone_finetuned.ckpt"), _RL_CFG),
}
CKPTS = [(n, *_KNOWN[n]) for n in os.environ.get("SPEC_CKPTS", "tismir,weighted_padcrop").split(",")]
MODES = os.environ.get("SPEC_MODES", "win,lap").split(",")

# SPEC_DATASET=bps: BPS-motif (32 Beethoven sonata first movements), already
# converted to URPattern's piece_dict + _ann.tsv layout in the eval bundle.
# load_piece/load_annotations read urpattern_eval.URPATTERN_BASE at call time,
# so pointing it at the bundle's folder is all that's needed.
DATASET = os.environ.get("SPEC_DATASET", "urpattern")
if DATASET == "bps":
    import urpattern_eval
    urpattern_eval.URPATTERN_BASE = os.environ.get(
        "SPEC_BPS_BASE", _os.path.join(_P.EVAL_ROOT, "dataset/URPattern-Dataset/Annotated"))
    DEFAULT_PIECES = [f"BPS-{i:02d}" for i in range(1, 33)]
else:
    DEFAULT_PIECES = QUALIFYING_26

# per-piece result tuples everywhere: mir_eval F/P/R in dp_boundary_discovery.score's
# order, then one count (clusters for win, patterns for lap/combo)
METRICS = ("est_f", "occ_f", "tl_f", "est_p", "est_r", "occ_p", "occ_r", "tl_p", "tl_r", "n_patterns")


def eot_tuple(eot):
    """est_occ_thr_metrics dict -> the first 9 METRICS entries"""
    e, o, t = eot["establishment"], eot["occurrence"], eot["three_layer"]
    return (e["f1"], o["f1"], t["f1"], e["precision"], e["recall"],
            o["precision"], o["recall"], t["precision"], t["recall"])


def _ks(s):
    """'8,16,eig' -> [8, 16, 'eig']"""
    return [x if x == "eig" else int(x) for x in s.split(",")]


# --- mode "win" ---
WIN_NOTES = [int(x) for x in os.environ.get("SPEC_WIN_NOTES", "1,5").split(",")]
WIN_KNN   = [int(x) for x in os.environ.get("SPEC_WIN_KNN", "5,10,20").split(",")]
WIN_KS    = _ks(os.environ.get("SPEC_WIN_KS", "8,16,32,eig"))
WIN_KMAX  = int(os.environ.get("SPEC_WIN_KMAX", "60"))   # eigengap search range upper bound

# --- mode "lap" ---
LAP_LAGS     = [int(x) for x in os.environ.get("SPEC_LAP_LAGS", "1,3,5").split(",")]
LAP_KNN      = [int(x) for x in os.environ.get("SPEC_LAP_KNN", "3,5,10").split(",")]
LAP_KS       = _ks(os.environ.get("SPEC_LAP_KS", "4,8,12,16,24,eig"))
LAP_KMAX     = int(os.environ.get("SPEC_LAP_KMAX", "32"))
LAP_MIN_LENS = [int(x) for x in os.environ.get("SPEC_LAP_MIN_LENS", "3,5").split(",")]
LAP_MAX_LEN  = int(os.environ.get("SPEC_LAP_MAX_LEN", "40"))   # same cap as dp_boundary_discovery
MIN_RECURRENCE = int(os.environ.get("SPEC_MIN_RECUR", "2"))

# --- mode "combo" (2026-11-03) ---
# Per-piece split of the first run: lap beat 5-note windows on pieces with
# long, rarely-repeated motifs and lost on short, densely-repeated ones, so
# the two are complementary (per-piece oracle 0.384 vs 0.318). combo scores,
# per piece, the fixed-window patterns alone, lap alone, and their UNION, and
# dumps annotation-free per-piece stats (run lengths, eigengap K, ...) to test
# whether anything unsupervised predicts which method wins.
COMBO_WIN_NOTES = int(os.environ.get("SPEC_COMBO_WIN_NOTES", "5"))
COMBO_LAP = os.environ.get("SPEC_COMBO_LAP", "lag3|knn10|keig|minlen3,lag3|knn5|k8|minlen3").split(",")
# Post-processing rules for lap's patterns (see apply_heuristic). lap reports
# ~6-8 patterns/piece on URPattern against ~3.2 true motifs, and every note is
# forced into SOME label, so these test whether pruning/splitting fixes that:
#   split       -- cut runs > 1.6x their label's median run length into
#                  median-length chunks (back-to-back repeats of a short
#                  motif share a label and merge into one long run)
#   droplargest -- drop the label covering the most notes (the likely
#                  catch-all "everything else" cluster)
#   topN        -- keep the N labels whose occurrences are most similar to
#                  each other (mean pairwise cosine of occurrence means)
#   recur3      -- a pattern needs >= 3 occurrences instead of 2
#   all         -- split + droplargest + top5
HEURISTICS = os.environ.get("SPEC_HEURISTICS", "none,split,droplargest,top3,top5,recur3,all").split(",")


def encode(model, pool, piece_dict):
    """Whole-piece encode with run_window_level's graph settings (max_dt=16),
    returning everything both modes need from ONE forward pass:
      concat        -- concatenated piece_dict (windows are cut from this)
      h, midi_to_row-- raw per-node output, for pool_embedding per window
      H, ids, part_of -- centred+normalized per-note embeddings in
                       concatenated-timeline order (one voice per contiguous
                       block), same ordering as dp_boundary_discovery."""
    lookup = _note_lookup(piece_dict)
    concat, _, note_provenance, _ = concatenate_parts(piece_dict)
    g = build_graph(concat, enable_temporal=True, max_dt=16,
                    horizontal_window_measures=BG_HORIZONTAL_WINDOW_MEASURES,
                    vertical_window=BG_VERTICAL_WINDOW)
    if g is None or not hasattr(g, "midi_idx") or g.midi_idx is None:
        return None
    with torch.no_grad():
        fwd = model._shared_step(Batch.from_data_list([g]).to(DEVICE), infer=True)
    h = fwd["h"]
    midi_to_row = {int(m): r for r, m in enumerate(g.midi_idx.tolist())}

    concat_onset = {}
    for m in concat["measures"]:
        for n in m["notes"]:
            concat_onset[n["midi_idx"]] = float(m["start"]) + float(n["start"])
    rows = sorted((concat_onset[m], m, r) for m, r in midi_to_row.items()
                  if m in lookup and m in concat_onset)
    if len(rows) < 12:
        return None
    ids = [m for _, m, _ in rows]
    H = h[[r for _, _, r in rows]].cpu().numpy()
    H = H - H.mean(axis=0, keepdims=True)
    nr = np.linalg.norm(H, axis=1, keepdims=True); nr[nr == 0] = 1.0
    part_of = [note_provenance[m][0] if m in note_provenance else -1 for m in ids]
    # sel_edges: the edges the model's EdgePredictor actually KEPT (learned
    # top-k, keep_mask applied by _shared_step(infer=True)); cand_edges: the
    # full build_graph candidate set. Both index h's rows (single-graph batch).
    # Used by graph_similarity_discovery.py; ignored by this script.
    return dict(concat=concat, h=h, midi_to_row=midi_to_row, H=H / nr, ids=ids,
                lookup=lookup, part_of=part_of,
                sel_edges=fwd["edge_index"].cpu().numpy(),
                cand_edges=g.edge_index.cpu().numpy())


# ---------------------------------------------------------------- spectral core

def knn_affinity(S, k, mutual=False, exclude=None):
    """Sparse affinity from a similarity matrix: keep each row's top-k
    neighbours (self and `exclude`-masked pairs never count), weight
    = clip(S, 0) + tiny floor so a kept edge is never weight-0.
    mutual=False -> union (edge if either end picked the other; standard for
    spectral clustering, keeps the graph connected); mutual=True -> both
    ends must pick each other (McFee & Ellis's recurrence graph -- sparser,
    fewer spurious links)."""
    n = S.shape[0]
    S = S.copy()
    np.fill_diagonal(S, -np.inf)
    if exclude is not None:
        S[exclude] = -np.inf
    k = min(k, n - 1)
    nbr = np.argpartition(-S, k - 1, axis=1)[:, :k]
    pick = np.zeros((n, n), dtype=bool)
    pick[np.repeat(np.arange(n), k), nbr.ravel()] = True
    pick &= np.isfinite(S)
    keep = (pick & pick.T) if mutual else (pick | pick.T)
    return np.where(keep, np.clip(S, 0, None) + 1e-6, 0.0)


def spectral_embedding(A, m):
    """Smallest-m eigenpairs of the symmetric normalized Laplacian
    I - D^-1/2 A D^-1/2. Dense eigh -- n is at most ~1700 notes here."""
    d = A.sum(axis=1)
    dm = 1.0 / np.sqrt(np.maximum(d, 1e-10))
    L = np.eye(len(A)) - dm[:, None] * A * dm[None, :]
    m = min(m, len(A))
    evals, evecs = eigh(L, subset_by_index=[0, m - 1])
    return evals, evecs


def eigengap_k(evals, kmax):
    """K = position of the largest gap among the first kmax eigenvalues
    (k >= 2). Fully unsupervised, same role auto_threshold plays for the
    linkage pipeline."""
    kmax = min(kmax, len(evals) - 1)
    if kmax < 2:
        return 2
    gaps = np.diff(evals[:kmax + 1])          # gaps[k-1] = evals[k] - evals[k-1]
    return int(np.argmax(gaps[1:]) + 2)


def spectral_labels(evals, evecs, k):
    """Ng-Jordan-Weiss: first k eigenvectors, row-normalize, k-means."""
    Y = evecs[:, :k]
    nr = np.linalg.norm(Y, axis=1, keepdims=True); nr[nr == 0] = 1.0
    return KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(Y / nr) + 1


def resolve_k(k, evals, kmax, n):
    k = eigengap_k(evals, kmax) if k == "eig" else k
    return max(2, min(k, n - 1))


# ---------------------------------------------------------------- mode "win"

def windows_and_sim(enc, pool, n_notes):
    """Same windows/pooling/centring as run_window_level. Snippets are kept
    aligned with the embeddings actually computed (a window with no graph
    rows is dropped from BOTH), so labels can't shift against snippets."""
    snippets, embs = [], []
    for _, snippet in make_note_count_windows(enc["concat"], n_notes=n_notes):
        rows = [enc["midi_to_row"][n["midi_idx"]] for m in snippet["measures"] for n in m["notes"]
                if n["midi_idx"] in enc["midi_to_row"]]
        if not rows:
            continue
        snippets.append(snippet)
        embs.append(pool_embedding(enc["h"][rows], pool).cpu().numpy())
    if len(embs) < 4:
        return None, None
    E = np.stack(embs)
    E = E - E.mean(axis=0, keepdims=True)
    nr = np.linalg.norm(E, axis=1, keepdims=True); nr[nr == 0] = 1.0
    E = E / nr
    return snippets, E @ E.T


def run_win(piece, piece_dict, snippets, sim):
    """-> {config_suffix: METRICS tuple} for one piece/window size."""
    out = {}

    def add(key, labels):
        eot = est_occ_thr_metrics(piece_dict, piece, snippets, labels)
        if eot is not None:
            out[key] = (*eot_tuple(eot), len(set(labels)))

    add("otsu", cluster_windows(sim, auto_threshold(sim)))
    m = max([WIN_KMAX] + [k for k in WIN_KS if k != "eig"]) + 1
    for knn in WIN_KNN:
        A = knn_affinity(sim, knn, mutual=False)
        evals, evecs = spectral_embedding(A, m)
        for k in WIN_KS:
            add(f"knn{knn}|k{k}", spectral_labels(evals, evecs, resolve_k(k, evals, WIN_KMAX, len(sim))))
    return out


# ---------------------------------------------------------------- mode "lap"

def lagged_similarity(S, blocks, d):
    """S_d[t,u] = mean_{j<d} S[t+j, u+j], each index clipped to its own
    voice block's last note (so a lagged window never reads across a seam)."""
    if d <= 1:
        return S
    n = len(S)
    end = np.empty(n, dtype=int)
    for a, b in blocks:
        end[a:b] = b - 1
    base = np.arange(n)
    Sd = np.zeros_like(S)
    for j in range(d):
        idx = np.minimum(base + j, end)
        Sd += S[np.ix_(idx, idx)]
    return Sd / d


def lap_affinity(H, S, blocks, lag, knn):
    n = len(S)
    Sd = lagged_similarity(S, blocks, lag)
    band = np.abs(np.subtract.outer(np.arange(n), np.arange(n))) < max(1, lag)
    R = knn_affinity(Sd, knn, mutual=True, exclude=band)

    D = np.zeros((n, n))
    pairs = [(t, t + 1) for a, b in blocks for t in range(a, b - 1)]
    if pairs:
        t0, t1 = np.array(pairs).T
        dist2 = np.sum((H[t0] - H[t1]) ** 2, axis=1)
        sigma2 = max(float(np.median(dist2)), 1e-6)
        w = np.exp(-dist2 / sigma2)
        D[t0, t1] = w; D[t1, t0] = w

    dR, dD = R.sum(axis=1), D.sum(axis=1)
    denom = float(np.sum((dR + dD) ** 2))
    mu = float(dD @ (dR + dD)) / denom if denom > 0 else 0.5
    return mu * R + (1 - mu) * D, mu


def label_runs(labels, blocks):
    """Contiguous same-label runs within each voice block -> (j, i, label)."""
    runs = []
    for a, b in blocks:
        s = a
        for t in range(a + 1, b + 1):
            if t == b or labels[t] != labels[s]:
                runs.append((s, t, int(labels[s])))
                s = t
    return runs


def run_lap(enc, ref):
    """-> {config_suffix: METRICS tuple}"""
    H, ids, lookup = enc["H"], enc["ids"], enc["lookup"]
    blocks = part_blocks(enc["part_of"])
    S = H @ H.T
    fixed = [k for k in LAP_KS if k != "eig"]
    m = max([LAP_KMAX] + fixed) + 1
    out = {}
    for lag in LAP_LAGS:
        for knn in LAP_KNN:
            A, mu = lap_affinity(H, S, blocks, lag, knn)
            evals, evecs = spectral_embedding(A, m)
            for k in LAP_KS:
                labels = spectral_labels(evals, evecs, resolve_k(k, evals, LAP_KMAX, len(S)))
                runs = label_runs(labels, blocks)
                for min_len in LAP_MIN_LENS:
                    kept = [r for r in runs if min_len <= r[1] - r[0] <= LAP_MAX_LEN]
                    est = segments_to_patterns(kept, ids, lookup, min_recurrence=MIN_RECURRENCE)
                    s = score(ref, est)
                    if s:
                        out[f"lag{lag}|knn{knn}|k{k}|minlen{min_len}"] = (*s, len(est))
    return out


# ---------------------------------------------------------------- mode "combo"

def lap_config_runs(enc, cfg):
    """One lap config ('lag3|knn10|keig|minlen3') -> (kept runs, stats). Same
    steps as run_lap, so apply_heuristic(..., "none") reproduces the first
    run's numbers (k-means is seeded)."""
    c = dict(re.match(r"(lag|knn|minlen|k)(\w+)", x).groups() for x in cfg.split("|"))
    lag, knn, min_len = int(c["lag"]), int(c["knn"]), int(c["minlen"])
    k = c["k"] if c["k"] == "eig" else int(c["k"])
    H = enc["H"]
    blocks = part_blocks(enc["part_of"])
    S = H @ H.T
    A, mu = lap_affinity(H, S, blocks, lag, knn)
    evals, evecs = spectral_embedding(A, max(LAP_KMAX, 0 if k == "eig" else k) + 1)
    kk = resolve_k(k, evals, LAP_KMAX, len(S))
    runs = label_runs(spectral_labels(evals, evecs, kk), blocks)
    kept = [r for r in runs if min_len <= r[1] - r[0] <= LAP_MAX_LEN]
    run_lens = [i - j for j, i, _ in runs]
    kept_lens = [i - j for j, i, _ in kept]
    stats = dict(K=kk, mu=mu, eigengap=float(evals[kk] - evals[kk - 1]),
                 n_runs=len(runs), median_run=float(np.median(run_lens)),
                 n_kept=len(kept), median_kept=float(np.median(kept_lens)) if kept else 0.0,
                 frac_notes_kept=sum(kept_lens) / len(S))
    return kept, stats


def split_long_runs(runs, factor=1.6):
    by_label = defaultdict(list)
    for r in runs:
        by_label[r[2]].append(r)
    out = []
    for label, rs in by_label.items():
        target = float(np.median([i - j for j, i, _ in rs]))
        for j, i, _ in rs:
            n_chunks = int(round((i - j) / target)) if i - j > factor * target else 1
            cuts = np.linspace(j, i, n_chunks + 1).round().astype(int)
            out.extend((int(a), int(b), label) for a, b in zip(cuts[:-1], cuts[1:]) if b > a)
    return out


def coherence(H, runs):
    """Mean pairwise cosine between a label's occurrence-mean vectors."""
    V = np.stack([H[j:i].mean(axis=0) for j, i, _ in runs])
    nr = np.linalg.norm(V, axis=1, keepdims=True); nr[nr == 0] = 1.0
    V = V / nr
    C = V @ V.T
    m = len(V)
    return float((C.sum() - m) / (m * (m - 1)))


def apply_heuristic(enc, runs, heur):
    """Kept lap runs -> mir_eval patterns after one post-processing rule
    (see HEURISTICS). 'none' is exactly segments_to_patterns."""
    steps = {"split", "droplargest", "top5"} if heur == "all" else {heur}
    if "split" in steps:
        runs = split_long_runs(runs)
    min_recur = 3 if "recur3" in steps else MIN_RECURRENCE
    by_label = defaultdict(list)
    for r in runs:
        by_label[r[2]].append(r)
    groups = [g for g in by_label.values() if len(g) >= min_recur]
    if "droplargest" in steps and len(groups) > 1:
        groups.remove(max(groups, key=lambda g: sum(i - j for j, i, _ in g)))
    top_n = next((int(s[3:]) for s in steps if s.startswith("top")), None)
    if top_n is not None:
        groups = sorted(groups, key=lambda g: -coherence(enc["H"], g))[:top_n]
    ids, lookup = enc["ids"], enc["lookup"]
    return [[sorted(lookup[ids[t]] for t in range(j, i)) for j, i, _ in g] for g in groups]


def run_combo(p, piece_dict, enc, pool, ref):
    """-> ({config_suffix: METRICS tuple}, per-piece stats)"""
    snippets, sim = windows_and_sim(enc, pool, COMBO_WIN_NOTES)
    if sim is None:
        return {}, {}
    win_pats = discovered_patterns_for_mir_eval(piece_dict, snippets, cluster_windows(sim, auto_threshold(sim)))
    out, feats = {}, dict(n_notes=len(enc["ids"]), n_parts=len(set(enc["part_of"])),
                          win_n_clusters=len(win_pats),
                          win_occ_per_cluster=float(np.mean([len(x) for x in win_pats])) if win_pats else 0.0)

    def add(key, est):
        s = score(ref, est)
        if s:
            out[key] = (*s, len(est))

    win_tag = f"{COMBO_WIN_NOTES}note"
    add(f"{win_tag}|otsu", win_pats)
    for cfg in COMBO_LAP:
        kept, st = lap_config_runs(enc, cfg)
        feats.update({f"{cfg}|{k}": v for k, v in st.items()})
        for heur in HEURISTICS:
            lap_pats = apply_heuristic(enc, kept, heur)
            add(f"lap|{cfg}|{heur}", lap_pats)
            if heur in ("none", "all"):
                add(f"union|{win_tag}+{cfg}|{heur}", win_pats + lap_pats)
    return out, feats


# ---------------------------------------------------------------- driver

def summarize(per_piece):
    """per_piece: {piece: tuple} -> aggregate dict. Occ is bimodal in this
    project (see project_degenerate_baseline_finding), so median + nonzero
    count are reported alongside the mean."""
    vals = np.array(list(per_piece.values()), dtype=float)
    occ = vals[:, 1]
    r = {k: float(vals[:, c].mean()) for c, k in enumerate(METRICS)}
    r.update(occ_median=float(np.median(occ)), nonzero=int((occ > 0).sum()), n=len(vals))
    return r


def main():
    pieces = sys.argv[1:] or DEFAULT_PIECES
    results = {}
    features = defaultdict(dict)           # combo only: ckpt -> piece -> annotation-free stats
    for ck_name, ck, ck_cfg in CKPTS:
        print(f"\n{'#'*72}\n# {ck_name}  modes={MODES}\n{'#'*72}", flush=True)
        model = load_model(ck, ck_cfg)
        pool = load_pool(ck)
        per_cfg = defaultdict(dict)        # key -> {piece: tuple}
        for p in pieces:
            t0 = time.time()
            try:
                piece_dict = load_piece(p)
                enc = encode(model, pool, piece_dict)
                if enc is None:
                    print(f"    skip {p}: no usable graph", flush=True); continue
                ref = true_patterns_for_mir_eval(piece_dict, p)
                if "win" in MODES:
                    for n_notes in WIN_NOTES:
                        snippets, sim = windows_and_sim(enc, pool, n_notes)
                        if sim is None:
                            continue
                        for suffix, v in run_win(p, piece_dict, snippets, sim).items():
                            per_cfg[f"{ck_name}|win|{n_notes}note|{suffix}"][p] = v
                if "lap" in MODES:
                    for suffix, v in run_lap(enc, ref).items():
                        per_cfg[f"{ck_name}|lap|{suffix}"][p] = v
                if "combo" in MODES:
                    scores, feats = run_combo(p, piece_dict, enc, pool, ref)
                    for suffix, v in scores.items():
                        per_cfg[f"{ck_name}|combo|{suffix}"][p] = v
                    features[ck_name][p] = {**feats, **{f"occ|{s}": v[1] for s, v in scores.items()}}
                print(f"  {p:32s} n={len(enc['ids']):5d}  ({time.time()-t0:.0f}s)", flush=True)
            except Exception as e:
                print(f"    !!! {p}: {type(e).__name__}: {e}", flush=True)
        del model

        for key, pp in per_cfg.items():
            r = summarize(pp)
            r["per_piece_occ"] = {p: v[1] for p, v in pp.items()}
            results[key] = r

    print(f"\n{'='*112}\nSUMMARY  dataset={DATASET}  ('pats' = mean clusters/piece for win, patterns/piece for lap/combo)")
    print(f"{'='*112}")
    print(f"{'config':54s} {'Est-P':>6} {'Est-R':>6} {'Est-F':>6} {'Occ-P':>6} {'Occ-R':>6} {'Occ-F':>6} "
          f"{'3L-F':>6} {'Occ>0':>7} {'pats':>5}")
    for mode in ("win", "lap", "combo"):
        rows = sorted(((k, r) for k, r in results.items() if f"|{mode}|" in k), key=lambda kv: -kv[1]["occ_f"])
        if not rows:
            continue
        print(f"--- {mode} (top 25 by Occ-F; every 'otsu' control row always shown) ---")
        shown = rows[:25] + [kv for kv in rows[25:] if kv[0].endswith("|otsu")]
        for k, r in shown:
            print(f"{k:54s} {r['est_p']:6.3f} {r['est_r']:6.3f} {r['est_f']:6.3f} {r['occ_p']:6.3f} "
                  f"{r['occ_r']:6.3f} {r['occ_f']:6.3f} {r['tl_f']:6.3f} "
                  f"{r['nonzero']:3d}/{r['n']:<3d} {r['n_patterns']:5.1f}")

    out_dir = os.environ.get("SPEC_OUT_DIR", os.getcwd())
    out = os.path.join(out_dir, "spectral_discovery.json")
    json.dump(results, open(out, "w"), indent=2)
    print(f"\nwrote {out}")
    if features:
        fout = os.path.join(out_dir, "spectral_piece_features.json")
        json.dump(features, open(fout, "w"), indent=2)
        print(f"wrote {fout}")


if __name__ == "__main__":
    main()
