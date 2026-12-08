"""
motif_multiscale.py

Sliding-window motif discovery, primarily at the 1-bar scale (hop 1 beat) --
the scale the v12 checkpoint was actually contrastively fine-tuned on (see
CKPT training script: --chunk-bars 1). On top of the existing per-window
embedding/clustering machinery in urpattern_eval.py:

Earlier versions of this pipeline also ran an independent 1-beat clustering
stage as a second, finer scale meant to refine 1-bar boundaries. Dropped:
an independent 1-beat pass re-encodes near-empty (often 1-2 note) windows
from scratch, which is exactly the case that turned out to be unreliable --
too little content for a clean intra/inter similarity split (auto_threshold
lands at the raw distribution's own mean there, not a real bimodal cut),
and the one training mechanism that specifically targets this
(fragmentation transforms) is the family that failed its note-count floor
most often during contrastive training, per v12's own training script
comment -- i.e. the LEAST reliably trained invariance of the bunch.
best_subspan_trim (see below) does the same fine-grained refinement job
without ever re-encoding a sparse window -- it works directly on the
already-reliable 1-bar embedding's own per-note rows. See
cascade_stage_defs's docstring for the full reasoning.

A 2-bar scale (hop 1 bar) also exists but is currently disabled pending a
threshold-calibration fix (see THRESHOLD_METHODS) -- when re-enabled, it
only MERGES nearby same-cluster 1-bar occurrences into a longer span
(motifs genuinely longer than a bar), never overrides or confines 1-bar
detections on its own. See cascade_stage_defs / run_cascade /
aggregate_occurrences for the actual definitions. Adds three things the
fixed-stride pattern maps don't have:

  1. Sounding-note window membership (not onset-only) -- a note that starts
     before a window and is still sounding inside it (a tie, or any note
     longer than the hop) is included in that window's embedding pool. The
     old onset-only windowing (urpattern_eval.make_beat_windows) drops such
     windows for having "too few notes" even when they're 100% covered by
     sound; see conversation for the pattern-map holes this caused.
  2. Non-max suppression -- neighboring hop positions overlap heavily and
     will trivially land in the same cluster; NMS keeps only the member of
     each temporally-overlapping run that's closest to its cluster centroid,
     so the output is a set of NON-overlapping "locked-on" spans instead of
     a wall of redundant near-duplicates.
  3. Best-subspan trimming -- since embeddings are node embeddings
     mean-pooled per window (see urpattern_eval.get_embeddings_padded_context),
     re-pooling any contiguous sub-span of a window's onset-sorted notes is
     nearly free. Every contiguous sub-span (down to a min_span_notes=2
     floor, to avoid degenerating to a single best-matching note) is scored
     directly against the cluster centroid, and the highest-similarity
     sub-span's own boundary becomes the reported span -- an exhaustive
     O(n^2) search over the window's typically 4-12 notes, strictly more
     thorough than the earlier leave-one-note-out occlusion approach (which
     only trimmed from the edges inward and could miss an interior
     sub-pattern, e.g. notes 3-6 of a longer window).

Each active scale, plus the final aggregated row, is drawn on one timeline,
so you can see each scale's raw result alongside the reconciled final
answer.

Usage:
    python motif_multiscale.py --piece Bach-CelloSuite1-3Courante \
        --ckpt ~/contrastive/runs/40songs_1bar_v12/backbone_finetuned.ckpt \
        --pad-beats 4.0 --out-dir ~/analysis_out/pattern_recognition/multiscale
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import os
import sys
import json
import argparse
import collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import urpattern_eval as U

DEVICE = U.DEVICE


# ---------------------------------------------------------------------------
# Sounding-note sliding windows
# ---------------------------------------------------------------------------

def make_sliding_windows(piece_dict, width_beats, hop_beats, start_time=None, end_time=None):
    """Sliding windows of `width_beats` at `hop_beats` stride, with SOUNDING
    membership: a note belongs to a window if its sounding interval
    [onset, onset+dur) overlaps the window's [t, t+width_beats), regardless
    of whether the note's onset itself falls inside. This is the fix for the
    onset-only definition in make_beat_windows -- a held note/tie no longer
    empties out every window it sustains through.

    No note-count floor: a window is kept if it has >=1 sounding note. Any
    stricter filtering (near-silent windows forming junk clusters, etc.) is
    left to the clustering/reporting stage, not baked in here -- see
    conversation: destructive filtering at extraction time is irreversible,
    filtering clusters downstream isn't.

    Returns (tag, snippet) pairs shaped like urpattern_eval.make_beat_windows'
    output (compatible with window_span / get_embeddings_padded_context),
    tagged with the real note set (sounding, not onset-only) so downstream
    pooling by midi_idx is correct.
    """
    all_notes = []
    for m in piece_dict["measures"]:
        m_start = float(m["start"])
        for n in m["notes"]:
            abs_start = m_start + float(n["start"])
            all_notes.append({**n, "_abs_start": abs_start, "_abs_end": abs_start + float(n.get("dur", 0))})

    if not all_notes:
        return []

    t_min = start_time if start_time is not None else min(n["_abs_start"] for n in all_notes)
    t_max = end_time if end_time is not None else max(n["_abs_start"] for n in all_notes)

    windows = []
    t = t_min
    while t <= t_max:
        t_end = t + width_beats
        window_notes = [n for n in all_notes if n["_abs_start"] < t_end and n["_abs_end"] > t]
        if not window_notes:
            t += hop_beats
            continue

        synthetic_measure = {
            "start": t,
            "dur": width_beats,
            "num": int(t),
            "notes": [{k: v for k, v in n.items() if not k.startswith("_")}
                      for n in window_notes],
        }
        snippet = {
            "name": piece_dict["name"],
            "metadata": {"beat_len": width_beats, "t_start": t},
            "measures": [synthetic_measure],
        }
        windows.append((f"t{t:.2f}", snippet))
        t += hop_beats

    return windows


def make_multiwidth_windows(piece_dict, grid_beats, widths, start_time=None, end_time=None):
    """Multi-width candidate generation on ONE shared grid: at every
    grid_beats-spaced position, generate one window per width in `widths`
    (e.g. [1.0, 1.5, 2.0, 2.5, 3.0, bar_beats]), all starting at the SAME
    grid position. Unlike independently-hopping multi-scale sliding (the old
    dropped cascade design), every width's windows share a common origin, so
    same-width occurrences of a recurring motif stay consistently framed
    relative to each other -- dense sliding at a single width with hop <
    width was found to fragment real recurring motifs across inconsistent
    per-occurrence framings (each occurrence catching a different partial
    view depending on where it happened to fall relative to the hop grid),
    preventing them from clustering above threshold at all even though the
    model embedded something meaningful at each occurrence. A shared grid
    fixes that for within-width comparisons while still searching multiple
    candidate motif lengths at once (real motifs shorter than a bar, or
    varying in length across a piece, aren't caught by a single fixed width
    -- see conversation re: Bach-CelloSuite1-3Courante's 1.5-beat vs 1-beat
    motifs).

    Same SOUNDING-note membership as make_sliding_windows (ties/held notes
    count in every window they sustain through), no note-count floor
    (filtering left to clustering/reporting). Returns a flat list of (tag,
    snippet) pairs across ALL widths combined; tag encodes both grid
    position and width for debugging, though downstream code
    (non_max_suppress) recovers width directly from each window's own span
    rather than parsing the tag.

    See non_max_suppress's docstring for why cross-width overlap is
    deliberately NOT resolved by this function or by clustering -- a wider
    window straddling two real back-to-back shorter occurrences must not be
    allowed to silently swallow both."""
    all_notes = []
    for m in piece_dict["measures"]:
        m_start = float(m["start"])
        for n in m["notes"]:
            abs_start = m_start + float(n["start"])
            all_notes.append({**n, "_abs_start": abs_start, "_abs_end": abs_start + float(n.get("dur", 0))})

    if not all_notes:
        return []

    t_min = start_time if start_time is not None else min(n["_abs_start"] for n in all_notes)
    t_max = end_time if end_time is not None else max(n["_abs_start"] for n in all_notes)

    windows = []
    t = t_min
    while t <= t_max:
        for width_beats in widths:
            t_end = t + width_beats
            window_notes = [n for n in all_notes if n["_abs_start"] < t_end and n["_abs_end"] > t]
            if not window_notes:
                continue

            synthetic_measure = {
                "start": t,
                "dur": width_beats,
                "num": int(t),
                "notes": [{k: v for k, v in n.items() if not k.startswith("_")}
                          for n in window_notes],
            }
            snippet = {
                "name": piece_dict["name"],
                "metadata": {"beat_len": width_beats, "t_start": t},
                "measures": [synthetic_measure],
            }
            windows.append((f"t{t:.2f}_w{width_beats:.2f}", snippet))
        t += grid_beats

    return windows


# ---------------------------------------------------------------------------
# Embedding with per-note rows retained (for occlusion)
# ---------------------------------------------------------------------------

def embed_windows_with_notes(model, piece_dict, windows, pad_beats=4.0):
    """Like urpattern_eval.get_embeddings_padded_context, but also returns
    the individual per-note embedding rows (keyed by midi_idx) alongside the
    pooled mean, so leave-one-note-out occlusion is just "drop a row and
    re-average" -- no extra encoder passes.

    Returns list of dicts: {tag, span, mean_emb, note_embs: {midi_idx: vec}}.
    Windows with no encodable notes are omitted (not returned as None) since
    callers here always want a dense list to cluster over.
    """
    results = []
    for tag, snippet in windows:
        start, end = U.window_span(snippet)
        padded = U._snippet_for_span(piece_dict, start - pad_beats, end + pad_beats)
        if not any(m["notes"] for m in padded["measures"]):
            continue

        piece = U.Piece.from_dict(padded)

        class _Single:
            pieces = None
            items = [(0, 0)]
            def __len__(self): return 1
            def __getitem__(self, _):
                return U.MidiDataset.collect_notes(
                    U.MidiDataset, self.pieces[0].measures, self.pieces[0].name)

        ds = _Single()
        ds.pieces = [piece]
        graph_ds = U.MidiGraphDataset(base_dataset=ds,
                                       p_mask_pitch=0.0, p_mask_dur=0.0, p_mask_pos=0.0)
        if len(graph_ds) == 0:
            continue

        data = graph_ds[0]
        if not hasattr(data, "midi_idx") or data.midi_idx is None:
            raise ValueError("graph has no midi_idx -- cannot map nodes back to the original window")
        midi_idx_to_row = {idx: row for row, idx in enumerate(data.midi_idx.tolist())}

        batch = U.Batch.from_data_list([data]).to(DEVICE)
        with __import__("torch").no_grad():
            out = model._shared_step(batch, infer=True)
            h = out["h"].cpu().numpy()

        # keep each note's real absolute onset alongside its embedding --
        # midi_idx is assigned by preprocessing iteration order, NOT
        # guaranteed to be onset order once a piece is polyphonic (e.g.
        # Mozart K465's four parts), so edge-trimming must sort on actual
        # onset time, not on midi_idx.
        window_note_onsets = {n["midi_idx"]: t_start_of(n, m)
                               for m in snippet["measures"] for n in m["notes"]}
        note_embs = {idx: h[midi_idx_to_row[idx]] for idx in window_note_onsets if idx in midi_idx_to_row}
        if not note_embs:
            continue

        mean_emb = np.mean(list(note_embs.values()), axis=0)
        results.append({
            "tag": tag, "span": (start, end), "mean_emb": mean_emb,
            "note_embs": note_embs,
            "note_onsets": {idx: window_note_onsets[idx] for idx in note_embs},
        })

    return results


# ---------------------------------------------------------------------------
# Clustering, NMS, occlusion trimming
# ---------------------------------------------------------------------------

def t_start_of(note, measure):
    """Absolute onset time of a note within its (synthetic, single-measure)
    window snippet -- note["start"] is relative to the measure it's in."""
    return float(measure["start"]) + float(note["start"])


def _cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


def _overlaps(span_a, span_b):
    return span_a[0] < span_b[1] and span_b[0] < span_a[1]


def _overlap_mask(embedded):
    """[n,n] bool matrix, True where two windows' spans temporally overlap
    (see _overlaps). Used to keep overlap pairs' trivially-inflated content-
    sharing similarity from driving CLUSTER FORMATION itself -- not just
    from corrupting the threshold value, which _pairwise_split already
    protects against. The threshold alone doesn't stop cluster_windows'
    average-linkage from using those same inflated similarities to chain
    temporally-adjacent-but-musically-unrelated regions together; this
    contamination existed before multiwidth too (see THRESHOLD_METHODS
    comments) but was rare enough with single-width sliding not to dominate
    -- multiwidth's much denser overlap structure makes it the dominant
    effect, confirmed empirically (one mega-cluster holding 55-61% of all
    final occurrences at threshold-percentile=75). Diagonal is False."""
    n = len(embedded)
    mask = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in range(i + 1, n):
            if _overlaps(embedded[i]["span"], embedded[j]["span"]):
                mask[i, j] = mask[j, i] = True
    return mask


def non_max_suppress(embedded, cluster_labels, centroids):
    """Within each (cluster, width) pair, group temporally-overlapping
    members (transitive chains -- a overlaps b, b overlaps c => one group
    even if a/c don't directly overlap) and keep only the member closest to
    its cluster centroid. Returns indices (into `embedded`) of the
    survivors.

    Grouping is scoped to a SHARED width, not just a shared cluster --
    critical once windows of multiple widths are in play (see
    make_multiwidth_windows). A wider window can legitimately overlap two
    real, separate, back-to-back SHORTER occurrences (it literally straddles
    the join between them) without being a redundant duplicate of either --
    collapsing across widths would let that wider window silently win NMS
    and erase both real shorter detections. Same-width overlap still means
    what it always meant (redundant re-framings of one occurrence, safe to
    collapse to one survivor); cross-width overlap is left unresolved here
    on purpose -- multiple different-width survivors CAN coexist at the same
    location after this function, for a human (or a later, more careful
    reconciliation step) to look at rather than losing them silently."""
    by_cluster = {}
    for i, c in enumerate(cluster_labels):
        width = round(embedded[i]["span"][1] - embedded[i]["span"][0], 6)
        by_cluster.setdefault((c, width), []).append(i)

    kept = []
    for (c, _width), idxs in by_cluster.items():
        idxs = sorted(idxs, key=lambda i: embedded[i]["span"][0])
        groups, cur = [], []
        cur_end = None
        for i in idxs:
            s, e = embedded[i]["span"]
            if cur and s < cur_end:
                cur.append(i)
                cur_end = max(cur_end, e)
            else:
                if cur:
                    groups.append(cur)
                cur = [i]
                cur_end = e
        if cur:
            groups.append(cur)

        centroid = centroids[c]
        for g in groups:
            best = max(g, key=lambda i: _cosine(embedded[i]["mean_emb"], centroid))
            kept.append(best)
    return sorted(kept)


def best_subspan_trim(window, centroid, min_span_notes=2):
    """Exhaustive search over every contiguous sub-span of a window's
    onset-sorted notes (down to min_span_notes, a floor that keeps this from
    degenerating to a single best-matching note), scoring each sub-span's
    own mean-pooled embedding directly against the cluster centroid. The
    highest-similarity sub-span wins. O(n^2) over n notes -- n is typically
    4-12 for a 1-bar window, so this is trivial cost, and it's strictly more
    thorough than edge-only occlusion trimming since it can locate an
    interior sub-pattern an edges-in approach would miss. Returns
    (kept_items, kept_note_embs, best_sim) where kept_items is the winning
    sub-span's (midi_idx, vec) pairs in onset order."""
    note_embs = window["note_embs"]
    onsets = window["note_onsets"]
    n = len(note_embs)
    items = sorted(note_embs.items(), key=lambda kv: onsets[kv[0]])  # real onset order, not midi_idx
    all_vecs = np.array([v for _, v in items])

    if n < min_span_notes:
        mean = all_vecs.mean(axis=0)
        return items, dict(items), _cosine(mean, centroid)

    best_sim, best_lo, best_hi = -np.inf, 0, n - 1
    for lo in range(n):
        for hi in range(lo + min_span_notes - 1, n):
            sub_mean = all_vecs[lo:hi + 1].mean(axis=0)
            sim = _cosine(sub_mean, centroid)
            if sim > best_sim:
                best_sim, best_lo, best_hi = sim, lo, hi

    kept_items = items[best_lo:best_hi + 1]
    kept_embs = dict(kept_items)
    return kept_items, kept_embs, best_sim


THRESHOLD_METHODS = ["otsu_all", "otsu_separated", "percentile_all", "percentile_separated", "fixed"]
# otsu_all: the untouched original -- Otsu over every pair, overlap included.
# otsu_separated ("option A"): Otsu, but only over temporally-separated
#   pairs -- excludes the overlap-contamination problem, keeps Otsu's
#   bimodal-split method.
# percentile_all ("option B"): percentile cutoff, but over every pair
#   (overlap included) -- replaces Otsu's method, doesn't address overlap
#   contamination on its own.
# percentile_separated ("A+B combined"): percentile cutoff over only
#   separated pairs -- what was hardcoded here before this was split into
#   four comparable options, per the "try A then B then both" plan that
#   skipped straight to the combined version without the other two to
#   compare against.
# fixed: a constant threshold (default 0.1), not derived from this piece's
#   own similarity distribution at all -- the reference point used before
#   auto_threshold/Otsu was introduced, per the user's recollection. Useful
#   baseline: if a dead-simple fixed cutoff does as well or better than the
#   fancier data-derived methods, that's a real signal the data-derived
#   approaches aren't adding value yet.
#
# otsu_overlap_check.py confirmed the miscalibration this addresses, two
# different ways: (1) for sliding scales (2bar/1bar), Otsu over the FULL
# pool includes temporally-overlapping neighbor windows that are trivially
# similar just from sharing most of the same notes (mean_sim ~0.55-0.63 for
# those pairs, vs ~-0.01 to -0.02 for genuinely separated pairs) -- that
# population pulls the threshold down, and 42-44% of genuinely SEPARATED
# pairs ended up above it, when real recurrence should be a small minority.
# (2) for 1beat (no overlapping pairs at all, so (1) doesn't apply), the
# threshold was STILL nearly at the distribution's own mean (mean~0,
# threshold~0.04, std~0.29) because short 1-beat windows don't carry enough
# distinctive content for a clean bimodal split to exist in the first place.


def _pairwise_split(embedded, sim):
    """(overlap_sims, separated_sims) -- the same split otsu_overlap_check.py
    used to diagnose this."""
    spans = [w["span"] for w in embedded]
    n = len(spans)
    overlap, separated = [], []
    for i in range(n):
        s_i, e_i = spans[i]
        for j in range(i + 1, n):
            s_j, e_j = spans[j]
            (overlap if (s_i < e_j and s_j < e_i) else separated).append(sim[i, j])
    return overlap, separated


def compute_threshold(embedded, sim, method="percentile_separated", percentile=95.0, fixed_value=0.1):
    if method not in THRESHOLD_METHODS:
        raise ValueError(f"unknown threshold method {method!r}, expected one of {THRESHOLD_METHODS}")
    if method == "fixed":
        return fixed_value
    if method == "otsu_all":
        return U.auto_threshold(sim)

    overlap, separated = _pairwise_split(embedded, sim)
    if method == "otsu_separated":
        if not separated:
            return U.auto_threshold(sim)  # degenerate: everything overlaps, fall back
        # auto_threshold(sim_matrix) only ever reads sim_matrix[np.triu_indices(n, k=1)]
        # -- feed it a synthetic square matrix sized so its upper triangle
        # has room for exactly len(separated) values, and place the
        # separated-pair similarities there. Position within the triangle
        # doesn't matter, only the resulting value distribution does.
        m = int(np.ceil((1 + np.sqrt(1 + 8 * len(separated))) / 2))
        sub = np.zeros((m, m))
        iu = np.triu_indices(m, k=1)
        sub[iu[0][:len(separated)], iu[1][:len(separated)]] = separated
        return U.auto_threshold(sub)
    if method == "percentile_all":
        all_pairs = overlap + separated
        return float(np.percentile(all_pairs, percentile)) if all_pairs else U.auto_threshold(sim)
    if method == "percentile_separated":
        if not separated:
            return U.auto_threshold(sim)
        return float(np.percentile(separated, percentile))


def cluster_and_refine(embedded, threshold_method="otsu_separated",
                        threshold_percentile=95.0, fixed_threshold=0.1):
    """Full per-scale pipeline: cosine-sim cluster -> centroid -> NMS ->
    best-subspan trim. Returns list of dicts describing each surviving,
    trimmed motif occurrence, plus the cluster->size map.

    Does NOT filter by cluster/recurrence size here anymore (used to, via a
    min_cluster_size param) -- with multiwidth candidate generation, a
    cluster's raw member count at this stage is contaminated by several
    different-width candidates all describing the SAME physical location,
    not genuine recurrence at different times in the piece. That let a
    pattern that only ever occurs ONCE clear a "recurs >=3 times" filter
    purely from width-redundancy at that one spot. Recurrence filtering now
    happens in aggregate_occurrences, AFTER reconcile_width_overlaps has
    collapsed same-location redundancy down to one occurrence each -- only
    then does counting cluster members actually mean "how many DIFFERENT
    times does this appear\"."""
    if len(embedded) < 2:
        return [], {}

    emb_matrix = np.array([w["mean_emb"] for w in embedded])
    # Center before clustering -- NOT optional. Raw cosine similarity across
    # a piece's own windows is inflated by a shared direction common to
    # nearly all of them (same phenomenon as centered_cosine_similarity.py /
    # this file's own evaluate() docstring: "Centering is the whole point...
    # not an optional extra"). urpattern_eval.py's real production pipeline
    # (evaluate(), center=True by default) always centers before calling
    # auto_threshold/cluster_windows; this function was calling
    # cosine_sim_matrix on raw embeddings directly, skipping that step --
    # confirmed as the likely cause of the smoke test's one massively
    # over-broad cluster (105 members) swallowing distinct motifs while
    # everything else fragmented into filtered-out singletons.
    centered_matrix = emb_matrix - emb_matrix.mean(axis=0)
    sim = U.cosine_sim_matrix(centered_matrix)
    threshold = compute_threshold(embedded, sim, method=threshold_method, percentile=threshold_percentile,
                                   fixed_value=fixed_threshold)
    # clustering itself must not be driven by temporally-overlapping pairs'
    # trivially-inflated content-sharing similarity -- see _overlap_mask's
    # docstring. threshold computation above is already safe (uses only
    # separated pairs via _pairwise_split); this is the separate step of
    # keeping those same overlap pairs from corrupting cluster_windows'
    # average-linkage merges.
    overlap_mask = _overlap_mask(embedded)
    cluster_sim = sim.copy()
    cluster_sim[overlap_mask] = -1.0
    labels = U.cluster_windows(cluster_sim, threshold)

    cluster_sizes = {}
    for l in labels:
        cluster_sizes[l] = cluster_sizes.get(l, 0) + 1

    centroids = {}
    for c in set(labels):
        idxs = [i for i, l in enumerate(labels) if l == c]
        centroids[c] = emb_matrix[idxs].mean(axis=0)

    survivor_idxs = non_max_suppress(embedded, labels, centroids)
    print(f"    [NMS] {len(embedded)} pre-NMS windows -> {len(survivor_idxs)} survivors "
          f"({len(set(labels))} clusters)", flush=True)

    occurrences = []
    for i in survivor_idxs:
        c = labels[i]
        w = embedded[i]
        kept_items, kept_embs, best_sim = best_subspan_trim(w, centroids[c])
        if not kept_items:
            continue
        # onset/offset of the trimmed note set define the refined span --
        # note dicts don't carry absolute time here, so derive it from the
        # window's own note list (start is relative to the synthetic
        # measure, which starts at the window's t_start).
        occurrences.append({
            "cluster": int(c),
            "cluster_size": cluster_sizes[c],
            "raw_span": w["span"],
            "kept_midi_idx": [idx for idx, _ in kept_items],
            "centroid_sim": best_sim,  # best-subspan similarity, not the full window's
        })

    return occurrences, cluster_sizes


def refine_span_from_notes(piece_dict, kept_midi_idx):
    """Map a set of kept midi_idx back to their real (start, end) in
    absolute beat time, using the source piece -- gives the trimmed
    occlusion span its real boundaries instead of the raw window's."""
    idx_set = set(kept_midi_idx)
    starts, ends = [], []
    for m in piece_dict["measures"]:
        m_start = float(m["start"])
        for n in m["notes"]:
            if n["midi_idx"] in idx_set:
                s = m_start + float(n["start"])
                starts.append(s)
                ends.append(s + float(n.get("dur", 0)))
    if not starts:
        return None
    return (min(starts), max(ends))


# ---------------------------------------------------------------------------
# Multi-scale CASCADE driver
# ---------------------------------------------------------------------------

# (name, width_beats, hop_beats). Each scale runs INDEPENDENTLY over the
# WHOLE piece -- no region confinement, no padding between scales (dropped
# after the first cascade design was found to compound errors: 2-bar is the
# scale where the model's own invariance is weakest, so having it define
# the "trusted" search region for everything else was backwards). 1-beat
# windows are non-overlapping (hop == width). Each scale's own clustering
# still uses cluster_and_refine's per-song... er, per-piece centering and
# NMS/occlusion-trim exactly as before -- only the region-confinement
# mechanism from the old cascade design is gone. See aggregate_occurrences
# for how the three independent results get reconciled into one final line
# afterward.
def infer_bar_beats(piece_dict):
    """Median measure duration (beats), robust to an occasional pickup/
    irregular measure -- NOT a hardcoded 4.0. Confirmed necessary the hard
    way: Bach-CelloSuite1-3Courante is a Courante, a triple-meter dance --
    its measures are 3.0 beats, not 4.0. A hardcoded "2bar = 8 beats"
    assumption was silently searching with the wrong window size for this
    piece's actual bar length the entire time (a real 2-bar span here is
    6.0 beats), which was very likely a major contributor to the first
    cascade smoke test's poor alignment with ground truth -- not just the
    (also real, separately fixed) missing-centering bug.

    This does NOT handle a genuine meter CHANGE mid-piece (confirmed on
    Mozart-K465-SQ19-1: 3/4 for the first 22/55 measures, then 4/4 -- see
    make_beat_windows_meter_aware's docstring) -- a single piece-wide median
    would blend two different bar lengths. Fine for pieces with one
    consistent meter throughout (this one included); swap in per-section
    beat_len via urpattern_eval.detect_time_sig_changes before trusting
    results on a piece with a real mid-piece meter change.
    """
    durs = [float(m["dur"]) for m in piece_dict["measures"] if m.get("dur")]
    if not durs:
        return 4.0
    return float(sorted(durs)[len(durs) // 2])


def cascade_stage_defs(bar_beats, widths=None):
    """(name, widths, grid_beats) per stage. Currently a single "multiwidth"
    stage: candidate windows at several widths (default 1, 1.5, 2, 2.5, 3
    beats, and this piece's own bar length -- pass `widths` to override, e.g.
    a narrower [1.0, 1.5, 2.0] to cut down on content-overlap noise between
    candidates), all anchored to the SAME 1-beat grid -- see
    make_multiwidth_windows. Supersedes the old single-width "1bar" sliding
    stage (kept as make_sliding_windows for other callers, e.g.
    motif_multiscale_sweep.py, which hasn't been updated yet).

    Why: dense single-width sliding (hop=1 beat < width=1 bar) was found to
    fragment real recurring motifs -- each occurrence gets a different
    partial framing depending on where it lands relative to the hop grid,
    which lowers occurrence-to-occurrence similarity enough that motifs can
    fail to cluster above threshold at all, even though the model embedded
    something meaningful at each occurrence. A shared grid across all widths
    keeps same-width framing consistent, fixing that, while explicitly
    searching multiple candidate motif lengths fixes the separate problem of
    real motifs shorter than a bar (confirmed on Bach-CelloSuite1-3Courante:
    1.5-beat motifs early, 1-beat motifs later) or multiple short motifs
    sharing one bar-width window, neither of which best_subspan_trim alone
    can rescue -- it only refines a window's boundary AFTER clustering
    already recognized it, it can't split a bar-level embedding that's
    already a blend of two unrelated short things.

    1beat used to be dropped as an independent stage because fragmentation
    transforms (the training signal for short/fragment invariance) failed
    their note-count floor too often to trust -- see combined_transforms.py's
    FR_MIN_NOTES_ABS. That's now fixed (fr_single 25%->92% success measured
    on the real training pool), which is what makes reintroducing short
    widths here viable again.

    Widths intentionally stop at 1 bar -- 2bar-and-up stays out of scope for
    now (still the weakest-invariance scale, unrelated to this change);
    aggregate_occurrences' 2bar-corroborated merge step simply never fires
    without a "2bar" key in stage_occurrences.

    non_max_suppress groups survivors by (cluster, width), NOT just cluster
    -- see its own docstring for why cross-width overlap is deliberately
    left unresolved rather than silently collapsed."""
    if widths is None:
        widths = [1.0, 1.5, 2.0, 2.5, 3.0, bar_beats]
    widths = sorted(set(widths))
    return [
        ("multiwidth", widths, 1.0),
    ]


def _finalize_occurrences(piece_dict, occurrences):
    for occ in occurrences:
        refined = refine_span_from_notes(piece_dict, occ["kept_midi_idx"])
        occ["span"] = refined if refined else occ["raw_span"]
    return occurrences


def embed_stages(model, piece_dict, embed_pad_beats, widths=None):
    """Embeds each scale's windows ONCE (see cascade_stage_defs, scaled to
    this piece's own bar length via infer_bar_beats) -- no region
    confinement, no cross-scale padding. Returns {stage_name:
    [embedded_window, ...], ...}, independent of any threshold/clustering
    choice, so a caller sweeping many threshold methods/percentiles over the
    SAME piece only pays the (expensive, per-window graph encoding) cost
    once per stage instead of once per threshold combination -- clustering
    itself is cheap (just numpy over already-computed embeddings). `widths`
    passed through to cascade_stage_defs (None = its own default)."""
    bar_beats = infer_bar_beats(piece_dict)
    stages = cascade_stage_defs(bar_beats, widths=widths)
    stage_embedded = {}
    for stage_name, widths, grid_beats in stages:
        windows = make_multiwidth_windows(piece_dict, grid_beats, widths)
        stage_embedded[stage_name] = (embed_windows_with_notes(model, piece_dict, windows, pad_beats=embed_pad_beats)
                                       if windows else [])
    return stage_embedded


def cluster_stages(stage_embedded, piece_dict, threshold_method="otsu_separated",
                    threshold_percentile=95.0, fixed_threshold=0.1):
    """Clusters/NMS/trims each scale's PRE-EMBEDDED windows (from
    embed_stages) under one threshold choice. Cheap relative to embedding --
    call this many times over the same embed_stages() output to sweep
    threshold methods without re-encoding anything. Returns {stage_name:
    [occurrence, ...], ...}. No recurrence-size filtering here -- see
    cluster_and_refine's docstring; that now happens in
    aggregate_occurrences instead, after cross-width reconciliation.

    Each occurrence carries both occ["span"] (post-occlusion-trim, the
    refined boundary) and occ["raw_span"] (the pre-trim NMS-survivor window
    span) -- compare scoring against each to tell whether occlusion trimming
    itself is helping or hurting, separately from whether clustering found
    the right windows to begin with."""
    stage_occurrences = {}
    for stage_name, embedded in stage_embedded.items():
        if not embedded:
            stage_occurrences[stage_name] = []
            continue
        occurrences, _ = cluster_and_refine(embedded, threshold_method=threshold_method,
                                             threshold_percentile=threshold_percentile,
                                             fixed_threshold=fixed_threshold)
        occurrences = _finalize_occurrences(piece_dict, occurrences)
        stage_occurrences[stage_name] = occurrences
    return stage_occurrences


def run_cascade(model, piece_dict, embed_pad_beats, threshold_method="otsu_separated",
                 threshold_percentile=95.0, fixed_threshold=0.1, widths=None):
    """Convenience wrapper: embed_stages + cluster_stages for a single
    threshold choice. Use embed_stages/cluster_stages directly instead when
    sweeping multiple threshold choices over the same piece."""
    stage_embedded = embed_stages(model, piece_dict, embed_pad_beats, widths=widths)
    return cluster_stages(stage_embedded, piece_dict,
                           threshold_method=threshold_method,
                           threshold_percentile=threshold_percentile,
                           fixed_threshold=fixed_threshold)


def reconcile_width_overlaps(occurrences):
    """Resolves cross-width overlap AFTER best_subspan_trim, at the level of
    final (already-trimmed) spans -- the thing non_max_suppress deliberately
    leaves alone (it only dedupes WITHIN a shared width; see its docstring).
    Once trimming has already happened, a wider window straddling two real
    shorter occurrences is no longer the concern it was pre-trim (trimming
    itself already pulled each candidate down to its own best-matching note
    span) -- what's left at this point is mostly genuine redundancy: several
    different starting widths converging on the same or overlapping final
    answer. Groups temporally-overlapping occurrences (transitive chains,
    same logic as non_max_suppress) regardless of width/cluster.

    Tie-break is (cluster_size, centroid_sim), NOT centroid_sim alone --
    confirmed necessary the hard way: a singleton cluster's centroid IS that
    single member's own embedding, so its centroid_sim is trivially exactly
    1.0 (measured mean=1.0000 over 11 singleton occurrences on a real piece,
    vs 0.9840 for genuinely-recurring clusters). Ranking by centroid_sim
    alone meant a spurious one-off singleton candidate would ALWAYS beat a
    real recurring motif's candidate at any location they overlap, silently
    deleting the real motif before min_recurrence filtering ever saw it --
    this was confirmed to collapse the aggregated output to nearly nothing
    on a real smoke test. Ranking by cluster_size first (more supporting
    evidence wins) fixes this without needing to special-case singletons;
    centroid_sim only breaks ties among equally-supported candidates.

    Only TRUE overlap (s2 < e1) triggers grouping; occurrences that merely
    touch/sit back-to-back are left as separate, same safety property
    non_max_suppress has."""
    occs = sorted(occurrences, key=lambda o: o["span"][0])
    groups, cur = [], []
    cur_end = None
    for occ in occs:
        s, e = occ["span"]
        if cur and s < cur_end:
            cur.append(occ)
            cur_end = max(cur_end, e)
        else:
            if cur:
                groups.append(cur)
            cur = [occ]
            cur_end = e
    if cur:
        groups.append(cur)
    return [max(g, key=lambda o: (o["cluster_size"], o["centroid_sim"])) for g in groups]


def aggregate_occurrences(stage_occurrences, min_recurrence=2):
    """Reconciles multiwidth occurrences (already best-subspan-trimmed to
    their real note extent by cluster_and_refine/_finalize_occurrences, then
    cross-width-reconciled by reconcile_width_overlaps -- see its docstring)
    with 2-bar corroboration: 2-bar occurrences are used only to MERGE
    nearby same-cluster occurrences into one longer span (catching motifs
    genuinely longer than a single bar) -- 2-bar never overrides or confines
    anything on its own, since it's the weakest-invariance scale. With 2bar
    currently out of scope (see cascade_stage_defs), this reduces to
    "multiwidth's own reconciled spans, unmerged" -- aggregate_occurrences
    degrades to that gracefully rather than needing a separate code path.

    min_recurrence filters here, AFTER reconcile_width_overlaps -- not in
    cluster_and_refine anymore (see its docstring for why: pre-reconciliation
    cluster size double-counts several different-width candidates describing
    one physical location as if they were separate recurrences). A cluster
    needs at least this many DISTINCT reconciled occurrences -- genuinely
    different times in the piece -- to be reported as a recurring pattern.
    """
    base = stage_occurrences.get("multiwidth", [])
    coarse = stage_occurrences.get("2bar", [])
    if not base:
        return []

    def overlap_beats(a, b):
        return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))

    refined = [{"span": occ["span"], "raw_span": occ["raw_span"], "cluster": occ["cluster"],
                "cluster_size": occ["cluster_size"], "centroid_sim": occ["centroid_sim"],
                "source": "multiwidth"} for occ in base]
    refined = reconcile_width_overlaps(refined)

    # recompute cluster_size on the RECONCILED list (distinct-location count,
    # not the raw pre-reconciliation candidate count) and filter on that
    recurrence_count = collections.Counter(o["cluster"] for o in refined)
    refined = [o for o in refined if recurrence_count[o["cluster"]] >= min_recurrence]
    for o in refined:
        o["cluster_size"] = recurrence_count[o["cluster"]]

    # merge refined occurrences that share a 2-bar occurrence's span AND the
    # same cluster id (same apparent motif, split across bar-level detections
    # that a longer 2-bar window caught as one continuous span)
    refined.sort(key=lambda o: o["span"][0])
    merged = []
    for occ in refined:
        covering_coarse = next((c for c in coarse if overlap_beats(occ["span"], c["span"]) > 0), None)
        if (merged and covering_coarse is not None
                and merged[-1]["cluster"] == occ["cluster"]
                and any(overlap_beats(merged[-1]["span"], c["span"]) > 0 for c in coarse if c is covering_coarse)):
            s0, e0 = merged[-1]["span"]
            s1, e1 = occ["span"]
            merged[-1]["span"] = (min(s0, s1), max(e0, e1))
            merged[-1]["source"] += "+2bar_merge"
        else:
            merged.append(dict(occ))

    return merged


def plot_multiscale_timeline(piece_dict, piece_name, scale_occurrences, out_path, true_runs=None):
    """Stacked timeline: optional true-motif row on top, then one row per
    scale (2bar, 1bar, ...), each row's spans being the NMS+occlusion-
    trimmed occurrences (non-overlapping within a scale by construction)."""
    scale_names = list(scale_occurrences.keys())
    n_scale_rows = len(scale_names)

    all_spans = []
    for occs in scale_occurrences.values():
        all_spans.extend(o["span"] for o in occs)
    if true_runs:
        all_spans.extend((s, e) for s, e, _ in true_runs)
    if not all_spans:
        print(f"  no occurrences at any scale for {piece_name}, skipping plot")
        return

    t_min = min(s for s, e in all_spans)
    t_max = max(e for s, e in all_spans)

    # color assignment: pool every scale's cluster ids into one palette so
    # the same color never means two different things across rows; match
    # against true motifs (if given) using combined vote across all scales.
    combined_motif_labels, combined_cluster_labels = [], []
    if true_runs:
        for occs in scale_occurrences.values():
            for o in occs:
                best_overlap, best_label = 0.0, -1
                for s, e, l in true_runs:
                    ov = max(0.0, min(o["span"][1], e) - max(o["span"][0], s))
                    if ov > best_overlap:
                        best_overlap, best_label = ov, l
                combined_motif_labels.append(best_label)
                combined_cluster_labels.append(o["cluster"])
    extra_labels = [l for _, _, l in true_runs] if true_runs else None
    motif_colors, cluster_colors, cluster_to_matched_motif = U._match_colors(
        combined_motif_labels or [-1], combined_cluster_labels or [0], extra_motif_labels=extra_labels)

    n_rows_total = n_scale_rows + (1 if true_runs else 0)
    row_h = 0.5
    fig_width = min(max(10, (t_max - t_min) * 0.35), 26)
    fig_h = 1.0 + row_h * n_rows_total + 0.8
    fig, axes = plt.subplots(n_rows_total, 1, figsize=(fig_width, fig_h), sharex=True)
    if n_rows_total == 1:
        axes = [axes]

    row_i = 0
    if true_runs:
        ax = axes[row_i]
        for s, e, l in true_runs:
            ax.barh(0, e - s, left=s, height=0.85, color=motif_colors.get(l, "#dddddd"),
                    edgecolor="white", linewidth=0.4, align="edge")
        ax.set_ylim(-0.15, 0.85)
        ax.set_yticks([])
        ax.set_ylabel("true motif", fontsize=9, rotation=0, ha="right", va="center")
        row_i += 1

    for scale_name in scale_names:
        ax = axes[row_i]
        occs = scale_occurrences[scale_name]
        for o in occs:
            s, e = o["span"]
            color = cluster_colors.get(o["cluster"], "#999999")
            ax.barh(0, e - s, left=s, height=0.85, color=color,
                    edgecolor="white", linewidth=0.4, align="edge")
        ax.set_ylim(-0.15, 0.85)
        ax.set_yticks([])
        ax.set_ylabel(scale_name, fontsize=9, rotation=0, ha="right", va="center")
        row_i += 1

    measure_starts = [float(m["start"]) for m in piece_dict["measures"] if t_min - 1 <= m["start"] <= t_max + 1]
    measure_nums = {float(m["start"]): m.get("num", "?") for m in piece_dict["measures"]}
    for ax in axes:
        for ms in measure_starts:
            ax.axvline(ms, color="#444444", linewidth=1.0, linestyle="--", alpha=0.9, zorder=3)
    axes[-1].set_xticks(measure_starts)
    axes[-1].set_xticklabels([f"M{measure_nums[ms]}" for ms in measure_starts], rotation=90, fontsize=7)
    axes[-1].set_xlim(t_min, t_max)
    axes[-1].set_xlabel("measure number (real time axis)")
    axes[0].set_title(f"{piece_name} -- multiscale sliding windows (NMS + occlusion-trimmed)",
                       fontweight="bold")

    handles = [
        mpatches.Patch(color=c,
                        label=(f"cluster {cl} (= motif {cluster_to_matched_motif[cl] + 1})"
                               if cl in cluster_to_matched_motif else f"cluster {cl}"))
        for cl, c in sorted(cluster_colors.items(), key=lambda kv: (kv[0] is None, kv[0]))
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.1),
               ncol=min(6, len(handles)), fontsize=7, title="model cluster")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved multiscale timeline -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--piece", required=True, help="URPattern annotated piece name, or unannotated:dataset:index")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pad-beats", type=float, default=4.0)
    ap.add_argument("--min-cluster-size", type=int, default=2,
                     help="minimum DISTINCT recurrences (post cross-width reconciliation, "
                          "genuinely different times in the piece -- see aggregate_occurrences) "
                          "for a cluster to be reported as a recurring pattern.")
    ap.add_argument("--threshold-method", choices=THRESHOLD_METHODS, default="otsu_separated",
                     help="see THRESHOLD_METHODS docstring: otsu_all (original), "
                          "otsu_separated (option A, DEFAULT -- data-adaptive per piece, avoids "
                          "overlap-pair contamination), percentile_all (option B), "
                          "percentile_separated (A+B combined), fixed (constant cutoff). "
                          "Percentile-based methods are no longer recommended -- empirically "
                          "worse F1 against ground truth than otsu_separated on real pieces, see "
                          "conversation.")
    ap.add_argument("--threshold-percentile", type=float, default=95.0,
                     help="for percentile_* methods: clustering threshold = this percentile "
                          "of the relevant pairs' similarity")
    ap.add_argument("--fixed-threshold", type=float, default=0.1,
                     help="for the 'fixed' method: constant threshold value")
    ap.add_argument("--out-dir", default=_os.path.join(_P.HOME_ANALYSIS_OUT, "pattern_recognition/multiscale"))
    ap.add_argument("--ckpt-label", default=None,
                     help="included in output filenames so different checkpoints on the same "
                          "piece don't collide (e.g. two runs both writing "
                          "multiscale_<piece>_<threshold>.json). Defaults to the checkpoint's "
                          "own parent directory name (e.g. '40songs_1bar_v12' or "
                          "'graph_edge_pretrain_dpitch').")
    ap.add_argument("--widths", default=None,
                     help="comma-separated candidate widths in beats, e.g. '1.0,1.5,2.0' -- "
                          "overrides cascade_stage_defs' default [1, 1.5, 2, 2.5, 3, bar_beats]. "
                          "Narrower sets mean less content-overlap between candidates (less for "
                          "the overlap-mask to suppress), at the cost of not searching longer "
                          "motif lengths.")
    args = ap.parse_args()
    widths = [float(w) for w in args.widths.split(",")] if args.widths else None

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_label = args.ckpt_label or os.path.basename(os.path.dirname(os.path.abspath(args.ckpt)))
    # threshold_method alone doesn't distinguish e.g. percentile_separated at
    # p95 vs p75 -- include whichever parameter that method actually uses so
    # different threshold sweeps on the same piece/checkpoint don't collide
    # on the same output filename (same bug as the earlier ckpt collision).
    if "percentile" in args.threshold_method:
        threshold_label = f"{args.threshold_method}_p{args.threshold_percentile:.0f}"
    elif args.threshold_method == "fixed":
        threshold_label = f"{args.threshold_method}_t{args.fixed_threshold:.3f}"
    else:
        threshold_label = args.threshold_method
    model = U.load_model(args.ckpt)

    true_runs = None
    if args.piece.startswith("unannotated:"):
        _, dataset, idx = args.piece.split(":")
        piece_dict = U.load_unannotated_song(dataset, index=int(idx))
        piece_name = piece_dict.get("name", f"{dataset}_{idx}")
    else:
        piece_dict = U.load_piece(args.piece)
        piece_dict = U.drop_pickup_measure(piece_dict)
        piece_name = args.piece
        note_to_motif = U.load_annotations(args.piece)
        true_runs = U.true_motif_runs(piece_dict, note_to_motif)

    bar_beats = infer_bar_beats(piece_dict)
    stages = cascade_stage_defs(bar_beats, widths=widths)
    print(f"  bar_beats={bar_beats} (inferred from this piece's own measures)")
    print(f"  cascade: {' -> '.join(s[0] for s in stages)}  widths={stages[0][1]}", flush=True)
    scale_occurrences = run_cascade(model, piece_dict, args.pad_beats,
                                     threshold_method=args.threshold_method,
                                     threshold_percentile=args.threshold_percentile,
                                     fixed_threshold=args.fixed_threshold,
                                     widths=widths)
    for stage_name, _, _ in stages:
        occs = scale_occurrences[stage_name]
        print(f"    [{stage_name}] searched whole piece independently -> {len(occs)} occurrences after NMS+trim")

    aggregated = aggregate_occurrences(scale_occurrences, min_recurrence=args.min_cluster_size)
    print(f"    [aggregated] multiwidth best-subspan-trimmed, cross-width-reconciled, "
          f"min_recurrence={args.min_cluster_size} -> {len(aggregated)} final occurrences")

    if true_runs:
        # true_motif_runs tiles the WHOLE piece including unannotated
        # stretches (label=-1); score_against_truth ignores the label, so
        # scoring against unfiltered true_runs lets IoU count matches
        # against background filler. Filter -1 out before scoring.
        scoring_true_runs = [(s, e, l) for s, e, l in true_runs if l != -1]
        # raw_span = the pre-best_subspan_trim NMS-survivor window (same
        # occurrences, same cluster/reconciliation decisions -- ONLY the
        # reported boundary differs), so this isolates what trimming itself
        # is doing to accuracy without re-running clustering at all.
        trimmed_iou = U.score_against_truth(aggregated, "span", scoring_true_runs)
        raw_iou = U.score_against_truth(aggregated, "raw_span", scoring_true_runs)
        print(f"    mean best-match IoU vs ground truth: trimmed={trimmed_iou:.4f}  "
              f"no_trim(raw)={raw_iou:.4f}", flush=True)
    plot_occurrences = dict(scale_occurrences)
    plot_occurrences["aggregated"] = aggregated

    out_png = os.path.join(args.out_dir, f"multiscale_{piece_name}_{ckpt_label}_{threshold_label}.png")
    plot_multiscale_timeline(piece_dict, piece_name, plot_occurrences, out_png, true_runs=true_runs)

    out_json = os.path.join(args.out_dir, f"multiscale_{piece_name}_{ckpt_label}_{threshold_label}.json")
    dump = {
        scale_name: [
            {"span": o["span"], "cluster": o["cluster"], "cluster_size": o["cluster_size"],
             "centroid_sim": o["centroid_sim"],
             **({"n_notes_kept": len(o["kept_midi_idx"])} if "kept_midi_idx" in o else {"source": o.get("source")})}
            for o in occs
        ]
        for scale_name, occs in plot_occurrences.items()
    }
    with open(out_json, "w") as f:
        json.dump(dump, f, indent=2)
    print(f"  Saved spans -> {out_json}")


if __name__ == "__main__":
    main()
