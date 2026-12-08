#!/usr/bin/env python3
"""
DP-based motif boundary discovery, per the design worked out with the user
2026-09-01 (their own meeting notes, formalized):

  1. Whole-piece encode -> per-note embeddings (validated pattern, matches
     note_similarity()/note_embeddings() elsewhere in this project).
  2. INITIAL per-note clustering (1-note-window Otsu-threshold clustering --
     the existing "1-note default" pipeline, minus the segmentation step
     that pipeline is missing).
  3. E-step: given current per-cluster centroids, solve a DP over the WHOLE
     PIECE for the globally optimal segmentation -- partition notes into
     non-overlapping segments maximizing sum of per-segment best-matching-
     centroid cosine similarity. This replaces greedy "grow until it stops
     improving" boundary search (which can get stuck) with a global optimum.
  4. M-step: recompute each cluster's centroid as the mean of its member
     SEGMENTS' average vectors (not individual notes anymore).
  5. Repeat E/M until the segmentation stops changing (or max_iters).

No minimum segment length in this first version -- per explicit instruction,
build the simplest version first and only add a floor (3 notes, if needed)
once we've actually observed the DP degenerating into trivial segments.
A MAXIMUM segment length is still applied (--max-len, default 40 notes),
both because motifs are short phrases and to keep the DP's O(n * max_len)
cost tractable for the longest pieces (~1700 notes).
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import sys, os, json, time
from collections import defaultdict
import numpy as np

# (repo code folders are on sys.path via paths.add_code_paths())
import torch
torch.set_num_threads(int(os.environ.get("DP_NUM_THREADS", "1")))
from torch_geometric.data import Batch

from urpattern_eval import (
    load_model, load_piece, _note_lookup, true_patterns_for_mir_eval,
    auto_threshold, cluster_windows, DEVICE,
)
from urpattern_eval_concatenated import concatenate_parts, build_graph
from qualifying_pieces import QUALIFYING_26
import mir_eval.pattern as mp

# DP_CKPT_ROOT (2026-09-08): when set, every checkpoint/config path below is
# built from this one root instead of the hardcoded cluster absolute paths --
# same single-root pattern as the M2BERT local bundle's TRAIN_ROOT. Lets this
# script run unmodified against a local_eval_bundle's checkpoints/ layout
# (checkpoints/<name>/<file>) on a laptop with no cluster filesystem at all.
_CKPT_ROOT = os.environ.get("DP_CKPT_ROOT")
if _CKPT_ROOT:
    TISMIR     = os.path.join(_CKPT_ROOT, "tismir", "epoch37-step357826-val_loss3.4517.ckpt")
    TISMIR_CFG = os.path.join(_CKPT_ROOT, "tismir", "config.yaml")
    V24 = os.path.join(_CKPT_ROOT, "v24", "backbone_finetuned.ckpt")
    V25 = os.path.join(_CKPT_ROOT, "v25", "backbone_finetuned.ckpt")
    V26 = os.path.join(_CKPT_ROOT, "v26", "backbone_finetuned.ckpt")
    V27 = os.path.join(_CKPT_ROOT, "v27", "backbone_finetuned.ckpt")
    SW_ORIG      = os.path.join(_CKPT_ROOT, "small-window-original", "backbone_finetuned.ckpt")
    SW_ORIG_CFG  = os.path.join(_CKPT_ROOT, "small-window-original", "config.yaml")
    SW_KTOP5     = os.path.join(_CKPT_ROOT, "small-window-ktop5", "backbone_finetuned.ckpt")
    SW_KTOP5_CFG = os.path.join(_CKPT_ROOT, "small-window-ktop5", "config.yaml")
    # -fixed: retrained 2026-09-11/12 after finding pattern_graph.py/dataset.py
    # were building training graphs with tismir's 4-bar/24 window instead of this
    # backbone's own 1-bar/12 -- the ORIGINAL small-window-*/ checkpoints above
    # are the pre-fix (wrong candidate-edge window) runs, kept only for the
    # record. Use -fixed for anything real.
    SW_ORIG_FIXED      = os.path.join(_CKPT_ROOT, "small-window-original-fixed", "backbone_finetuned.ckpt")
    SW_ORIG_FIXED_CFG  = os.path.join(_CKPT_ROOT, "small-window-original-fixed", "config.yaml")
    SW_KTOP5_FIXED     = os.path.join(_CKPT_ROOT, "small-window-ktop5-fixed", "backbone_finetuned.ckpt")
    SW_KTOP5_FIXED_CFG = os.path.join(_CKPT_ROOT, "small-window-ktop5-fixed", "config.yaml")
else:
    TISMIR     = _os.path.join(_P.PRETRAIN_SCRATCH, "4bar-2beat-rhythm-pitch-top20/epoch37-step357826-val_loss3.4517.ckpt")
    TISMIR_CFG = _os.path.join(_P.PRETRAIN_SCRATCH, "4bar-2beat-rhythm-pitch-top20/config.yaml")
    V24 = _P.run_path("40songs_1bar_v24_tismir_cpu/backbone_finetuned.ckpt")
    V25 = _P.run_path("40songs_1bar_v25_noteloss_cpu/backbone_finetuned.ckpt")
    V26 = _P.run_path("v26/backbone_finetuned.ckpt")
    V27 = _P.run_path("v27/backbone_finetuned.ckpt")
    SW_ORIG      = _P.run_path("small-window-original/backbone_finetuned.ckpt")
    SW_ORIG_CFG  = _P.run_path("small-window-original/config.yaml")
    SW_KTOP5     = _P.run_path("small-window-ktop5/backbone_finetuned.ckpt")
    SW_KTOP5_CFG = _P.run_path("small-window-ktop5/config.yaml")
    SW_ORIG_FIXED      = _P.run_path("small-window-original-fixed/backbone_finetuned.ckpt")
    SW_ORIG_FIXED_CFG  = _P.run_path("small-window-original-fixed/config.yaml")
    SW_KTOP5_FIXED     = _P.run_path("small-window-ktop5-fixed/backbone_finetuned.ckpt")
    SW_KTOP5_FIXED_CFG = _P.run_path("small-window-ktop5-fixed/config.yaml")
# v26/v27 both fine-tuned from the tismir backbone, so they share its config,
# same as v24/v25 -- matches the convention already used by the other eval
# scripts' checkpoint registries (encoding_context_compare.py, etc).
#
# small-window-* were fine-tuned from a DIFFERENT pretrain backbone (1-bar
# horizontal window, vertical_window=12, and -- for -ktop5 -- a unified k_top=5
# edge budget instead of the native k_top_horizontal=3/k_top_vertical=2). Each
# carries its OWN config.yaml next to its checkpoint (the -ktop5 one already has
# the k_top override baked in), NOT TISMIR_CFG. They ALSO require the candidate
# edge pool to be built with the matching reach -- set these env vars when
# running a small-window-* checkpoint or the graphs won't match training:
#     PG_HORIZONTAL_WINDOW_MEASURES=1  PG_VERTICAL_WINDOW=12
_KNOWN = {
    "tismir": (TISMIR, TISMIR_CFG),
    "v24":    (V24, TISMIR_CFG),
    "v25":    (V25, TISMIR_CFG),
    "v26":    (V26, TISMIR_CFG),
    "v27":    (V27, TISMIR_CFG),
    "small-window-original": (SW_ORIG, SW_ORIG_CFG),
    "small-window-ktop5":    (SW_KTOP5, SW_KTOP5_CFG),
    "small-window-original-fixed": (SW_ORIG_FIXED, SW_ORIG_FIXED_CFG),
    "small-window-ktop5-fixed":    (SW_KTOP5_FIXED, SW_KTOP5_FIXED_CFG),
}
CKPTS = [(n, *_KNOWN[n]) for n in os.environ.get("DP_CKPTS", "tismir").split(",")]

# Same PG_HORIZONTAL_WINDOW_MEASURES/PG_VERTICAL_WINDOW env vars used to fix the
# training-side candidate-edge window (pattern_graph.py/dataset.py) -- this is
# the SEPARATE eval-side graph builder (urpattern_eval_concatenated.build_graph),
# which had its own independent hardcoded horizontal_window_measures=4/
# vertical_window=24 defaults. Must be set for small-window-* checkpoints or the
# candidate edge pool at eval time won't match what the model was trained on.
# Defaults (4/24) reproduce prior behavior exactly for tismir/v24-v27.
BG_HORIZONTAL_WINDOW_MEASURES = int(os.environ.get("PG_HORIZONTAL_WINDOW_MEASURES", "4"))
BG_VERTICAL_WINDOW = int(os.environ.get("PG_VERTICAL_WINDOW", "24"))
print(f"[dp_boundary_discovery] build_graph horizontal_window_measures={BG_HORIZONTAL_WINDOW_MEASURES} "
      f"vertical_window={BG_VERTICAL_WINDOW} (PG_HORIZONTAL_WINDOW_MEASURES/PG_VERTICAL_WINDOW, defaults=4/24=tismir)")

MAX_LEN     = int(os.environ.get("DP_MAX_SEG_LEN", "40"))
MIN_LEN     = int(os.environ.get("DP_MIN_SEG_LEN", "3"))   # backstop; see PENALTY docstring for the real fix
MAX_ITERS   = int(os.environ.get("DP_MAX_ITERS", "10"))
MIN_RECURRENCE = int(os.environ.get("DP_MIN_RECUR", "2"))
# Fixed per-segment cost, charged once regardless of segment length -- without
# it, the DP degenerates to one segment per note (confirmed 2026-09-01:
# segs == n on both smoke-test pieces, never converging). A segment's average
# embedding is naturally LESS similar to any centroid than a single note's
# own embedding is (averaging dilutes alignment), so maximizing total
# similarity with no cost for adding segments always prefers fragmentation.
# The penalty is amortized over a segment's length, so merging two adjacent
# segments is worthwhile whenever the combined score doesn't drop by more
# than the penalty saved by paying it once instead of twice -- same principle
# as PELT's changepoint penalty. Swept like every other threshold in this
# project rather than fixed to one guessed value.
PENALTIES = [float(x) for x in os.environ.get("DP_PENALTIES", "0.0,0.1,0.2,0.3,0.5").split(",")]

# MIN_LEN sweep (2026-09-03): confirmed via a DP_MIN_SEG_LEN=1 smoke test that
# MIN_LEN is NOT a dead-code backstop -- at penalty=0.5, removing it collapses
# 87-94% of segments to <3 notes and roughly halves Occ-F. That means MIN_LEN
# is doing most of the real anti-fragmentation work, not the penalty -- so,
# like every other threshold here, it should be swept rather than left fixed
# at a guessed value of 3. Defaults to just [MIN_LEN] (old single-value
# behavior) unless DP_MIN_LENS is set.
MIN_LENS = [int(x) for x in os.environ.get("DP_MIN_LENS", str(MIN_LEN)).split(",")]

# Multi-restart (2026-09-03): em_segment's E-step is a DP (deterministic,
# globally optimal given its centroids), but the OUTER EM loop is still
# classic coordinate-ascent -- sensitive to its one deterministic init
# (init_labels from a single auto_threshold() call). Each offset here perturbs
# that threshold to get a genuinely different initial K/clustering; every
# offset's EM run is scored by dp_objective_score() (the DP's own internal
# objective against ITS OWN final centroids -- never touches ground truth,
# so this is a fair, principled selection rule) and the best-scoring restart
# is kept. Defaults to "0.0" (single restart, old behavior) unless
# DP_RESTART_OFFSETS is set to a comma list, e.g. "-0.1,-0.05,0.0,0.05,0.1".
RESTART_OFFSETS = [float(x) for x in os.environ.get("DP_RESTART_OFFSETS", "0.0").split(",")]

# Init method (2026-09-08): the default init ("threshold") derives BOTH K and
# per-note cluster membership from a single global similarity-threshold cut
# (auto_threshold/cluster_windows). Nothing about that stops two genuinely
# different motifs from starting out with similar-enough embeddings to land
# on the same side of the cut. "farthest" keeps that same threshold cut ONLY
# to decide K, then re-seeds cluster membership with k-means++-style
# farthest-point sampling: repeatedly pick the note least similar to every
# center chosen so far, then assign every note to its nearest chosen center.
# This directly maximizes how separated the INITIAL centroids are, which a
# global threshold cut does not attempt. Defaults to "threshold" (old
# behavior, byte-for-byte) unless DP_INIT_METHOD=farthest.
INIT_METHOD = os.environ.get("DP_INIT_METHOD", "threshold")

# Weighted centroid (2026-09-08): the M-step below was previously an
# unweighted mean over every segment assigned to a cluster -- a segment that
# only marginally matched its assigned centroid counts exactly as much as
# one that matched it strongly, so a handful of weak/marginal segments can
# drag a centroid away from the segments that actually belong there. When
# enabled, each segment's contribution to the new centroid is weighted by
# its own cosine similarity to the centroid it was assigned under in the
# E-step that produced it (floored at a small positive epsilon, since
# np.average requires nonnegative weights). Off by default (old behavior)
# unless DP_WEIGHTED_CENTROID=1.
WEIGHTED_CENTROID = os.environ.get("DP_WEIGHTED_CENTROID", "0") == "1"


def note_embeddings(model, piece_dict):
    """Whole-piece per-note embeddings, ordered by CONCATENATED-timeline
    position (not true original onset time) -- so a single voice/part's
    notes stay contiguous, which is the entire point of concatenate_parts.
    Sorting by TRUE onset time (the previous behavior, inherited from
    align_refine.py) silently re-interleaves voices by real simultaneous
    timing, which is exactly what broke segmentation on polyphonic pieces
    (confirmed 2026-09-02 via dp_debug_one_piece.py: Bach-Invention1, a
    2-voice piece, had 165 fragmented true-motif spans on 458 notes;
    Debussy-Syrinx, monophonic, had only 24 on 243 notes).

    Also returns `part_of[t]` -- which original part note t belongs to, so
    segment_dp can additionally be restricted to never cross a part
    boundary even for the rare segment that would otherwise straddle the
    seam between one voice's block and the next."""
    lookup = _note_lookup(piece_dict)
    concat, _, note_provenance, _ = concatenate_parts(piece_dict)
    g = build_graph(concat, horizontal_window_measures=BG_HORIZONTAL_WINDOW_MEASURES,
                     vertical_window=BG_VERTICAL_WINDOW)
    if g is None or not hasattr(g, "midi_idx"):
        return None, None, None, None
    with torch.no_grad():
        h = model._shared_step(Batch.from_data_list([g]).to(DEVICE), infer=True)["h"].cpu().numpy()

    concat_onset = {}
    for m in concat["measures"]:
        for n in m["notes"]:
            concat_onset[n["midi_idx"]] = float(m["start"]) + float(n["start"])

    rows = sorted(((concat_onset[int(m)], int(m), r) for r, m in enumerate(g.midi_idx.tolist())
                   if int(m) in lookup and int(m) in concat_onset))
    if len(rows) < 12:
        return None, None, None, None
    ids = [m for _, m, _ in rows]
    H = h[[r for _, _, r in rows]]
    part_of = [note_provenance[m][0] if m in note_provenance else -1 for m in ids]
    H = H - H.mean(axis=0, keepdims=True)
    nr = np.linalg.norm(H, axis=1, keepdims=True); nr[nr == 0] = 1.0
    return H / nr, ids, lookup, part_of


def segment_dp(H, centroids, max_len=MAX_LEN, min_len=MIN_LEN, penalty=0.0):
    """DP: partition H's n rows into non-overlapping segments maximizing
    total best-matching-centroid cosine similarity MINUS a fixed per-segment
    penalty (charged once per segment regardless of length -- see PENALTIES
    above for why this is necessary, not optional). Vectorized over segment
    start position via prefix sums, so this is O(n * max_len * (D + K)),
    not O(n^3) -- tractable for the ~1700-note pieces in this set.

    Returns a list of (start, end, cluster_label) segments covering [0, n),
    in order, from backtracking the DP.
    """
    n, D = H.shape
    K = centroids.shape[0]
    prefix = np.zeros((n + 1, D))
    prefix[1:] = np.cumsum(H, axis=0)

    NEG = -1e18
    best = np.full(n + 1, NEG)
    best[0] = 0.0
    seg_len = np.zeros(n + 1, dtype=int)
    seg_lbl = np.zeros(n + 1, dtype=int)

    for i in range(1, n + 1):
        lo = max(0, i - max_len)
        hi = i - min_len
        if hi < lo:
            continue
        js = np.arange(lo, hi + 1)
        lens = (i - js).astype(float).reshape(-1, 1)
        sums = prefix[i] - prefix[js]
        means = sums / lens
        norms = np.linalg.norm(means, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        means_n = means / norms
        sims = means_n @ centroids.T          # (len(js), K)
        best_k = sims.argmax(axis=1)
        best_sim = sims[np.arange(len(js)), best_k]
        scores = best[js] + best_sim - penalty
        bi = int(scores.argmax())
        if scores[bi] <= NEG:
            continue
        best[i] = scores[bi]
        seg_len[i] = i - js[bi]
        seg_lbl[i] = best_k[bi]

    segments = []
    i = n
    while i > 0 and seg_len[i] > 0:
        L = int(seg_len[i])
        j = i - L
        segments.append((j, i, int(seg_lbl[i])))
        i = j
    segments.reverse()
    return segments


def part_blocks(part_of):
    """Contiguous index ranges where part_of is constant. Once notes are
    ordered by concatenated-timeline position (see note_embeddings), each
    voice/part is already one contiguous block -- these are the ranges
    segment_dp gets run on SEPARATELY, so no segment can cross a part
    boundary even at the seam between two blocks."""
    blocks = []
    start = 0
    for t in range(1, len(part_of) + 1):
        if t == len(part_of) or part_of[t] != part_of[start]:
            blocks.append((start, t))
            start = t
    return blocks


def farthest_point_init(H, K, seed=0):
    """K-means++-style seeding for the initial per-note clustering: pick K
    notes as centers, each chosen to be as dissimilar as possible from every
    center already chosen, then assign every note to its nearest center.

    H rows are already unit-norm (see note_embeddings), so dot products are
    cosine similarity directly. `max_sim_to_centers[t]` tracks, for note t,
    the similarity to the CLOSEST center chosen so far; the next center is
    the note with the SMALLEST such value, i.e. the note farthest from every
    center chosen so far. This explicitly maximizes initial centroid
    separation, unlike the default threshold-based init, which can leave two
    genuinely different motifs on the same side of one global similarity cut.

    Returns per-note init_labels, same interface as cluster_windows's
    threshold-based labels (an int array of length H.shape[0])."""
    n = H.shape[0]
    rng = np.random.RandomState(seed)
    first = int(rng.randint(n))
    centers = [first]
    max_sim_to_centers = H @ H[first]
    for _ in range(1, K):
        next_idx = int(np.argmin(max_sim_to_centers))
        centers.append(next_idx)
        sim_to_new = H @ H[next_idx]
        max_sim_to_centers = np.maximum(max_sim_to_centers, sim_to_new)
    centroid_vecs = H[centers]
    sims = H @ centroid_vecs.T
    return sims.argmax(axis=1)


def em_segment(H, init_labels, part_of, max_iters=MAX_ITERS, max_len=MAX_LEN, min_len=MIN_LEN, penalty=0.0,
               weighted_centroid=WEIGHTED_CENTROID):
    """E/M-style loop: DP-segment against current centroids (E-step),
    recompute centroids from the resulting segments (M-step), repeat until
    the segmentation stops changing or max_iters is hit. The E-step runs
    segment_dp separately per contiguous part-block (see part_blocks) so no
    segment ever spans two different voices -- the M-step still pools
    segments from ALL blocks together when recomputing centroids, so the
    same motif stated in different voices (imitative counterpoint) still
    gets recognized as one pattern.

    weighted_centroid: if True, each segment's contribution to its cluster's
    new centroid is weighted by that segment's own cosine similarity to the
    centroid it was assigned under in the E-step that produced it (the
    centroids from the PREVIOUS iteration, not the ones being computed now),
    floored at a small epsilon since np.average requires nonnegative
    weights. If False (default), every assigned segment counts equally, as
    before."""
    K = int(init_labels.max()) + 1
    D = H.shape[1]
    blocks = part_blocks(part_of)
    prev_segments = None
    prev_centroids = None

    for it in range(max_iters):
        if prev_segments is None:
            centroids = np.stack([
                H[init_labels == k].mean(axis=0) if (init_labels == k).any() else np.zeros(D)
                for k in range(K)
            ])
        else:
            group_vecs = defaultdict(list)
            group_wts = defaultdict(list)
            for (j, i, k) in prev_segments:
                seg_mean = H[j:i].mean(axis=0)
                group_vecs[k].append(seg_mean)
                if weighted_centroid and prev_centroids is not None:
                    nrm = np.linalg.norm(seg_mean)
                    seg_mean_n = seg_mean / nrm if nrm > 0 else seg_mean
                    w = max(float(seg_mean_n @ prev_centroids[k]), 1e-6)
                else:
                    w = 1.0
                group_wts[k].append(w)
            centroids = np.stack([
                np.average(group_vecs[k], axis=0, weights=group_wts[k]) if k in group_vecs else np.zeros(D)
                for k in range(K)
            ])
        norms = np.linalg.norm(centroids, axis=1, keepdims=True); norms[norms == 0] = 1.0
        centroids = centroids / norms

        segments = []
        for (bs, be) in blocks:
            for (j, i, k) in segment_dp(H[bs:be], centroids, max_len=max_len, min_len=min_len, penalty=penalty):
                segments.append((bs + j, bs + i, k))

        if prev_segments is not None and segments == prev_segments:
            return segments, it
        prev_segments = segments
        prev_centroids = centroids

    return prev_segments, max_iters


def _centroids_from_segments(H, segments, K):
    """Recompute centroids from a FINAL segmentation, mirroring em_segment's
    own M-step exactly -- used by dp_objective_score so scoring a finished
    run never needs em_segment to change its return signature."""
    D = H.shape[1]
    group_means = defaultdict(list)
    for (j, i, k) in segments:
        group_means[k].append(H[j:i].mean(axis=0))
    centroids = np.stack([
        np.mean(group_means[k], axis=0) if k in group_means else np.zeros(D)
        for k in range(K)
    ])
    norms = np.linalg.norm(centroids, axis=1, keepdims=True); norms[norms == 0] = 1.0
    return centroids / norms


def dp_objective_score(H, segments, penalty):
    """The DP's own internal objective, recomputed from a FINAL segmentation
    against ITS OWN final centroids -- NEVER touches ground truth. Used to
    pick the best of several EM restarts (see RESTART_OFFSETS) on a
    principled, unsupervised basis: total best-matching-centroid similarity
    minus a flat per-segment penalty, summed over every segment. Higher is
    better (same convention segment_dp's own DP maximizes internally)."""
    if not segments:
        return -1e18
    K = max(k for (_, _, k) in segments) + 1
    centroids = _centroids_from_segments(H, segments, K)
    total = 0.0
    for (j, i, k) in segments:
        seg_mean = H[j:i].mean(axis=0)
        nrm = np.linalg.norm(seg_mean)
        if nrm > 0:
            seg_mean = seg_mean / nrm
        total += float(seg_mean @ centroids[k]) - penalty
    return total


def em_segment_multi_restart(H, sim, part_of, offsets=(0.0,), max_iters=MAX_ITERS,
                              max_len=MAX_LEN, min_len=MIN_LEN, penalty=0.0,
                              init_method=INIT_METHOD, weighted_centroid=WEIGHTED_CENTROID):
    """Runs em_segment once per threshold offset in `offsets` (each perturbing
    auto_threshold(sim) to get a genuinely different initial K/clustering --
    em_segment's own E-step is a global-optimum DP, but the OUTER EM loop is
    still classic coordinate-ascent and sensitive to its one deterministic
    init), scores each finished run with dp_objective_score (unsupervised),
    and returns the best-scoring run. With offsets=(0.0,) (the default) this
    is exactly the old single-restart behavior, just wrapped -- so existing
    callers see no change unless they opt into more restarts.

    init_method: "threshold" (default) uses the offset threshold cut for
    BOTH K and per-note initial labels, unchanged from before. "farthest"
    uses that same cut only to decide K, then re-seeds initial labels with
    farthest_point_init for better-separated starting centroids -- each
    offset still gives a different K (and a different random seed for the
    farthest-point search, derived from the offset), so restarts remain
    genuinely different runs.

    Returns (segments, n_iters, offset_used, converged) -- `converged` is
    False when that restart's em_segment hit max_iters without its
    segmentation settling (see the 2026-09-03 convergence-tracking addition
    in main())."""
    base_threshold = auto_threshold(sim)
    best = None
    for off in offsets:
        threshold = max(1e-6, base_threshold + off)
        k_labels = np.array(cluster_windows(sim, threshold))
        if len(k_labels) == 0:
            continue
        if init_method == "farthest":
            K = int(k_labels.max()) + 1
            seed = int(round((off + 1.0) * 1000))
            init_labels = farthest_point_init(H, K, seed=seed)
        else:
            init_labels = k_labels
        segments, n_iters = em_segment(H, init_labels, part_of, max_iters=max_iters,
                                        max_len=max_len, min_len=min_len, penalty=penalty,
                                        weighted_centroid=weighted_centroid)
        score = dp_objective_score(H, segments, penalty)
        converged = n_iters < max_iters
        if best is None or score > best[0]:
            best = (score, segments, n_iters, off, converged)
    _, segments, n_iters, off, converged = best
    return segments, n_iters, off, converged


def score(ref, est):
    if not ref or not est:
        return None
    est_f, est_p, est_r = mp.establishment_FPR(ref, est)
    occ_f, occ_p, occ_r = mp.occurrence_FPR(ref, est)
    tl_f, tl_p, tl_r = mp.three_layer_FPR(ref, est)
    return (est_f, occ_f, tl_f, est_p, est_r, occ_p, occ_r, tl_p, tl_r)


def segments_to_patterns(segments, ids, lookup, min_recurrence=MIN_RECURRENCE):
    by_cluster = defaultdict(list)
    for (j, i, k) in segments:
        occ = sorted(lookup[ids[t]] for t in range(j, i))
        if occ:
            by_cluster[k].append(occ)
    return [occs for occs in by_cluster.values() if len(occs) >= min_recurrence]


def main():
    pieces = sys.argv[1:] or QUALIFYING_26
    results = {}
    for ck_name, ck, ck_cfg in CKPTS:
        print(f"\n{'#'*72}\n# {ck_name}  init={INIT_METHOD}  weighted_centroid={WEIGHTED_CENTROID}\n{'#'*72}", flush=True)
        model = load_model(ck, ck_cfg)

        # cache whole-piece encode ONCE per piece -- doesn't depend on
        # penalty/min_len/restart offset, only the DP/E-M loop does, so
        # re-running the encoder for every swept value would be wasted work.
        # `sim` (not a fixed init_labels) is cached now, since
        # em_segment_multi_restart derives its own init clustering per
        # restart offset from sim itself.
        cache = {}
        for p in pieces:
            try:
                piece_dict = load_piece(p)
                H, ids, lookup, part_of = note_embeddings(model, piece_dict)
                if H is None:
                    print(f"    skip {p}: no usable graph", flush=True); continue
                sim = H @ H.T
                cache[p] = (piece_dict, H, ids, lookup, sim, part_of,
                            true_patterns_for_mir_eval(piece_dict, p))
            except Exception as e:
                print(f"    !!! {p}: {type(e).__name__}: {e}", flush=True)
        del model

        for penalty in PENALTIES:
            for min_len in MIN_LENS:
                key = f"{ck_name}|penalty{penalty}"
                if len(MIN_LENS) > 1:
                    key += f"|minlen{min_len}"
                if INIT_METHOD != "threshold":
                    key += f"|init{INIT_METHOD}"
                if WEIGHTED_CENTROID:
                    key += "|wtd"
                acc, npat, nseg, niters = [], [], [], []
                all_seg_lens = []  # instrumentation: is MIN_LEN ever actually binding,
                                    # or does the penalty alone already keep segments
                                    # >=min_len notes? (see MIN_LENS comment above)
                n_not_converged = 0  # (2026-09-03) how many pieces hit MAX_ITERS
                                      # without their segmentation settling -- a
                                      # result riding on an arbitrary iteration cap
                                      # rather than a real fixed point is worth
                                      # knowing about, not silently accepted.
                t0_all = time.time()
                for p, (piece_dict, H, ids, lookup, sim, part_of, ref) in cache.items():
                    t0 = time.time()
                    try:
                        segments, n_iters, restart_off, converged = em_segment_multi_restart(
                            H, sim, part_of, offsets=RESTART_OFFSETS, min_len=min_len, penalty=penalty)
                        nseg.append(len(segments))
                        niters.append(n_iters)
                        all_seg_lens.extend(i - j for (j, i, k) in segments)
                        if not converged:
                            n_not_converged += 1

                        est = segments_to_patterns(segments, ids, lookup)
                        npat.append(len(est))
                        s = score(ref, est)
                        if s:
                            acc.append(s)
                        restart_tag = f" restart_off={restart_off:+.2f}" if len(RESTART_OFFSETS) > 1 else ""
                        conv_tag = "" if converged else "  [NOT CONVERGED]"
                        print(f"  {p:32s} n={len(ids):5d} segs={len(segments):4d} pats={len(est):3d} "
                              f"iters={n_iters}  Est={s[0] if s else 0:.3f} Occ={s[1] if s else 0:.3f} "
                              f"3L={s[2] if s else 0:.3f} ({time.time()-t0:.0f}s){restart_tag}{conv_tag}", flush=True)
                    except Exception as e:
                        print(f"  !!! {p} [{key}]: {type(e).__name__}: {e}", flush=True)

                if acc:
                    a = np.mean(acc, axis=0)
                    occ_vals = [x[1] for x in acc]
                    nz = sum(1 for x in occ_vals if x > 0)
                    # conditional mean: how good is the DP when it actually finds
                    # something, vs the unconditional mean (which is dragged down
                    # by pieces where it finds nothing at all -- a genuinely
                    # different question from "does it work on this piece").
                    occ_nz_mean = float(np.mean([x for x in occ_vals if x > 0])) if nz else 0.0
                    results[key] = dict(est=a[0], occ=a[1], tl=a[2],
                                        est_p=a[3], est_r=a[4], occ_p=a[5], occ_r=a[6],
                                        tl_p=a[7], tl_r=a[8], nonzero=nz, n=len(acc),
                                        occ_given_nonzero=occ_nz_mean,
                                        mean_patterns=float(np.mean(npat)),
                                        mean_segments=float(np.mean(nseg)),
                                        mean_iters=float(np.mean(niters)),
                                        n_not_converged=n_not_converged)
                    print(f"\n  {key}: Est={a[0]:.3f}(P={a[3]:.3f} R={a[4]:.3f})  "
                          f"Occ={a[1]:.3f}(P={a[5]:.3f} R={a[6]:.3f})  3L={a[2]:.3f}(P={a[7]:.3f} R={a[8]:.3f})  "
                          f"Occ>0 {nz}/{len(acc)}  Occ|nonzero={occ_nz_mean:.3f}  "
                          f"segs/piece={np.mean(nseg):.0f}  pats/piece={np.mean(npat):.0f}  "
                          f"avg_iters={np.mean(niters):.1f}  not_converged={n_not_converged}/{len(niters)}  "
                          f"({time.time()-t0_all:.0f}s total)", flush=True)
                    # is MIN_LEN ever actually binding, or does the penalty alone
                    # already keep segments >=min_len notes? Run with a lower
                    # DP_MIN_LENS value in the same sweep to compare directly --
                    # if min(all_seg_lens) here is still >=min_len anyway, the
                    # floor is dead code at this (penalty, min_len) combination.
                    if all_seg_lens:
                        lens = np.array(all_seg_lens)
                        below_floor = int((lens < min_len).sum())
                        print(f"    segment lengths: min={lens.min()} p5={np.percentile(lens,5):.1f} "
                              f"median={np.median(lens):.1f}  ({below_floor}/{len(lens)} would be "
                              f"<{min_len} notes -- this run's MIN_LEN={min_len})", flush=True)

    print(f"\n{'='*90}\nSUMMARY  (headline PatternGraph: Occ 0.344 [unverified] | verified v25 5-note: 0.320)\n{'='*90}")
    for k, r in sorted(results.items(), key=lambda kv: -kv[1]["occ"]):
        print(f"{k:32s} Est={r['est']:.3f} Occ={r['occ']:.3f} 3L={r['tl']:.3f}  "
              f"Occ>0 {r['nonzero']}/{r['n']}  Occ|nonzero={r['occ_given_nonzero']:.3f}  "
              f"segs={r['mean_segments']:.0f}  pats={r['mean_patterns']:.0f}  "
              f"not_converged={r.get('n_not_converged', 0)}/{r['n']}")

    out = os.path.join(os.environ.get("DP_OUT_DIR", os.getcwd()), "dp_boundary_discovery.json")
    json.dump(results, open(out, "w"), indent=2)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
