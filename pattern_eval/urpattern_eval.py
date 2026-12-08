"""
urpattern_eval.py

Evaluate the pretrain (or contrastive) encoder on URPattern annotated motif data.
Uses ground-truth motif labels from the TSV to compute:
  - Intra-motif cosine similarity (same motif label pairs)
  - Inter-motif cosine similarity (different motif label pairs)
  - Gap = intra - inter  (higher = better motif discrimination)

Also prints a table showing cluster assignment vs true motif label for each window.

Best used with MONOPHONIC pieces (1 part) to avoid melody extraction issues:
  - Bach-CelloSuite1-3Courante  (40 bars, 4 motifs)
  - Debussy-Syrinx              (35 bars, 2 motifs)

Usage:
    python urpattern_eval.py \\
        --piece    Bach-CelloSuite1-3Courante \\
        --checkpoint ~/runs/graph_edge_pretrain/epoch39-step107839-val_loss2.7500.ckpt \\
        --bar_len  4 \\
        --threshold 0.93 \\
        --output_dir ~/transformations/results/urpattern_eval

    # compare pretrain vs contrastive:
    python urpattern_eval.py \\
        --piece Bach-CelloSuite1-3Courante \\
        --checkpoint ~/runs/graph_edge_pretrain/epoch39-step107839-val_loss2.7500.ckpt \\
                     ~/runs/contrastive_melody/encoder_contrastive.ckpt \\
        --labels pretrain contrastive \\
        --output_dir ~/transformations/results/urpattern_eval
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import os
EVAL_ROOT = _P.EVAL_ROOT  # dataset/, checkpoints/, moemb/ -- see paths.py

import os
import sys
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import defaultdict, Counter
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score, silhouette_score

import torch

sys.path.insert(0, _P.RAMODEL_DIR)
from ramodel.datasets.midi import MidiDataset, Piece
from ramodel.datasets.midi_graph import MidiGraphDataset
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch_geometric.data import Batch


URPATTERN_BASE = os.path.join(EVAL_ROOT, "dataset/URPattern-Dataset/Annotated")


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(checkpoint_path, cfg_path=None):
    """cfg_path defaults to graph_edge_pretrain/config.yaml (the old,
    non-dpitch architecture) for backward compatibility with every existing
    caller/checkpoint. A checkpoint whose backbone architecture actually
    differs -- e.g. the dpitch-fixed v17/v18 backbones, which add a dpitch
    edge field -- MUST pass the matching cfg_path, or that checkpoint's
    dpitch adapter weights will silently show up as "missing" here and never
    get loaded (same failure mode fixed in analyze_transforms.py's
    load_model -- see that file's comment for the full explanation)."""
    print(f"Loading {checkpoint_path} (device={DEVICE})")
    ckpt = torch.load(os.path.expanduser(checkpoint_path),
                      map_location="cpu", weights_only=False)
    cfg_path = os.path.expanduser(cfg_path) if cfg_path else _os.path.join(_P.PRETRAIN_HOME, "graph_edge_pretrain/config.yaml")
    cfg = OmegaConf.load(cfg_path)
    # RAModel 57d0f6e ("REINFORCEMENT training", pulled 2026-11-12) made
    # EdgePredictor default to scorer_arch=role_pair (source/destination
    # projections, 3D+F scorer input). A config that never mentions
    # scorer_arch was saved before the option existed and trained with the old
    # [zi,zj,zi*zj,zi-zj] pair layout (4D+F), so it must load as legacy_pair --
    # otherwise edge_pred.mlp.0 is the wrong width and load_state_dict fails.
    # Configs that set it explicitly (e.g. RL_h10v10: role_pair) are untouched.
    ep = cfg.model.get("edge_pred")
    if ep is not None and str(ep.get("_target_", "")).endswith("EdgePredictor") \
            and "scorer_arch" not in ep:
        ep.scorer_arch = "legacy_pair"
    model = instantiate(cfg.model)
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    print(f"  arch: {cfg_path} -- missing={len(missing)} unexpected={len(unexpected)}")
    model.eval()
    model.to(DEVICE)
    return model


def load_pool(ckpt_path, hidden=128):
    """Load a trained GlobalAttention pooling gate from a backbone_finetuned.ckpt
    saved with --pool attention (see contrastive/train_contrastive.py). Returns
    None if the checkpoint has no 'pool_state_dict' key (every checkpoint before
    --pool existed, and any run that used the mean-pooling default) -- callers
    must treat None as "fall back to mean pooling", not an error.

    NOTE (scope): this file has ~30 other scripts importing it
    (urpattern_per_voice_histogram.py, the padding_sweep_*.py scripts, etc. --
    grep `from urpattern_eval import` if you need the full list). Only
    get_embedding/get_embeddings_whole_piece (main()'s own call sites) were
    updated to accept and use a pool argument. get_embeddings_by_part and
    get_embeddings_padded_context, and every script that imports this module
    directly, still hardcode mean pooling -- they need the same additive
    `pool=None` treatment before attention-pooled checkpoints would do
    anything different there.
    """
    ckpt = torch.load(os.path.expanduser(ckpt_path), map_location="cpu", weights_only=False)
    state = ckpt.get("pool_state_dict")
    if state is None:
        return None
    from torch_geometric.nn import GlobalAttention
    pool = GlobalAttention(gate_nn=torch.nn.Linear(hidden, 1))
    pool.load_state_dict(state)
    pool.eval()
    pool.to(DEVICE)
    return pool


def ensure_parts(d):
    """Return `d` guaranteed to carry a top-level "parts" count.

    RAModel's ismir2026 Piece.from_dict does `parts=int(d["parts"])` with no
    default, while main's tolerated the key being absent. Whole-piece dicts from
    load_piece always have it, but WINDOW SNIPPETS built by make_windows /
    make_beat_windows / make_note_count_windows carry only name/metadata/measures
    -- so any snippet handed to Piece.from_dict raises KeyError: 'parts' on that
    branch. Derive it from the notes rather than assuming 1, so a polyphonic
    snippet still reports its true part count.
    """
    if "parts" in d:
        return d
    parts = {n.get("part", 0) for m in d.get("measures", []) for n in m.get("notes", [])}
    return {**d, "parts": (max(parts) + 1) if parts else 1}


def pool_embedding(h, pool=None):
    """h: [N, hidden] torch tensor, per-node backbone output for ONE graph
    (not a Batch). pool=None -> mean pooling (the existing default
    everywhere in this file); pool=<GlobalAttention> -> attention pooling,
    must be the gate that actually matches how the checkpoint was trained
    (see load_pool). Returns a 1D torch tensor, same as h.mean(dim=0) did.
    """
    if pool is None:
        return h.mean(dim=0)
    batch_idx = torch.zeros(h.size(0), dtype=torch.long, device=h.device)
    with torch.no_grad():
        return pool(h, batch_idx, size=1).squeeze(0)


def load_proj_head(path):
    """Load a contrastive run's projection head from its full_finetuned.ckpt
    ({"backbone": ..., "proj": ...}, saved by train_contrastive.py) and
    rebuild the exact ProjectionHead module (Linear -> BatchNorm1d -> ReLU ->
    Linear) from the state dict's own shapes -- no import from ~/contrastive
    needed. Frozen-backbone runs (backbone-lr-scale 0.0) keep ALL their
    contrastive learning in this head, so evaluating without it just measures
    the untouched pretrain backbone (confirmed: v9/v11 backbones differ by
    <=5e-4 per weight)."""
    import torch.nn as nn
    ckpt = torch.load(os.path.expanduser(path), map_location="cpu", weights_only=False)
    sd = ckpt["proj"]
    in_dim, hidden = sd["net.0.weight"].shape[1], sd["net.0.weight"].shape[0]
    out_dim = sd["net.3.weight"].shape[0]
    proj = nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.BatchNorm1d(hidden),
        nn.ReLU(inplace=True),
        nn.Linear(hidden, out_dim),
    )
    proj.load_state_dict({k[len("net."):]: v for k, v in sd.items()})
    proj.eval()
    print(f"  proj head <- {path} ({in_dim} -> {hidden} -> {out_dim})")
    return proj


def apply_proj_head(proj, embeddings):
    """Apply a loaded projection head to an (N, D) numpy embedding array
    (post-pooling, matching where the head sits in training)."""
    import numpy as _np
    with torch.no_grad():
        out = proj(torch.as_tensor(_np.asarray(embeddings), dtype=torch.float32))
    return out.numpy()


def get_embedding(model, piece_dict, pool=None):
    """Embed a single snippet dict → 1D numpy vector. pool=None -> mean
    pooling (default, unchanged); pool=<GlobalAttention from load_pool> ->
    attention pooling matching how the checkpoint was trained."""
    piece = Piece.from_dict(ensure_parts(piece_dict))

    class _Single:
        pieces = None
        items = [(0, 0)]
        def __len__(self): return 1
        def __getitem__(self, _):
            return MidiDataset.collect_notes(
                MidiDataset, self.pieces[0].measures, self.pieces[0].name)

    ds = _Single()
    ds.pieces = [piece]
    graph_ds = MidiGraphDataset(base_dataset=ds,
                                p_mask_pitch=0.0, p_mask_dur=0.0, p_mask_pos=0.0)
    if len(graph_ds) == 0:
        return None
    batch = Batch.from_data_list([graph_ds[0]]).to(DEVICE)
    with torch.no_grad():
        out = model._shared_step(batch, infer=True)
        h = out["h"]
    return pool_embedding(h, pool).cpu().numpy()


def get_embeddings_by_part(model, piece_dict):
    """Like get_embedding, but returns {part_id: pooled_vector} instead of
    one blended vector -- pools only the node embeddings belonging to each
    part, not all of them together.

    Deliberately does NOT build a separate single-voice graph per part --
    the full polyphonic graph is still encoded once (so every note's
    embedding is still informed by the real cross-voice context the model
    was trained on: harmonic/vertical edges to other voices, etc.), only
    the final pooling step is changed to average just one part's own node
    rows instead of every node in the window. This targets a specific,
    confirmed failure mode: whole-window pooling blends every simultaneous
    voice into one vector, so on a piece built from constant imitation
    between comparably-weighted independent voices (e.g. a 2-part Bach
    invention), a recurring motif's embedding gets contaminated by whatever
    the OTHER voice happens to be doing at each occurrence -- which differs
    every time -- diluting real similarity between genuine repeats of the
    same motif. Confirmed as the likely cause of Bach-Invention1 showing
    ~zero intra/inter separation on every checkpoint tested, unlike every
    other piece in this project.

    Returns {} if the window has no encodable notes."""
    piece = Piece.from_dict(ensure_parts(piece_dict))

    class _Single:
        pieces = None
        items = [(0, 0)]
        def __len__(self): return 1
        def __getitem__(self, _):
            return MidiDataset.collect_notes(
                MidiDataset, self.pieces[0].measures, self.pieces[0].name)

    ds = _Single()
    ds.pieces = [piece]
    graph_ds = MidiGraphDataset(base_dataset=ds,
                                p_mask_pitch=0.0, p_mask_dur=0.0, p_mask_pos=0.0)
    if len(graph_ds) == 0:
        return {}
    data = graph_ds[0]
    if not hasattr(data, "part") or data.part is None:
        return {}
    batch = Batch.from_data_list([data]).to(DEVICE)
    with torch.no_grad():
        out = model._shared_step(batch, infer=True)
        h = out["h"]
    parts = data.part.cpu()
    result = {}
    for part_id in parts.unique().tolist():
        mask = (parts == part_id)
        if mask.any():
            result[part_id] = h[mask.to(DEVICE)].mean(dim=0).cpu().numpy()
    return result


def get_embeddings_whole_piece(model, piece_dict, windows, pool=None):
    """Encode the ENTIRE piece as ONE graph, then pool per-window subsets of
    the resulting per-node embeddings afterward -- one encoder pass, many
    pooling extracts, instead of one encoder pass per window.

    pool=None -> mean pooling (default, unchanged); pool=<GlobalAttention
    from load_pool> -> attention pooling matching how the checkpoint was
    trained.

    Why: the model's own edge-building caps connections at ~4 bars (see
    midi_graph.py's build_candidates), but our windows (1-beat, 1-bar) are
    usually much smaller than that reach -- so a note near a small window's
    edge never even gets the CHANCE to connect to its true local neighbors,
    since they're simply not in the input at all. That truncation is
    alignment-dependent: the SAME motif recurring twice lands at different
    phase offsets relative to the window grid each time, so one occurrence
    might sit cleanly inside a window while another gets chopped -- adding
    noise to exactly the "are these the same" comparison Gap/ARI measure.
    Whole-piece encoding gives every note its true neighbors regardless of
    where any window boundary falls; only the POOLING (not the encoding) is
    windowed.

    windows: (tag, snippet) pairs from make_windows/make_beat_windows -- used
    only to know which midi_idx values fall in each window's time range, not
    re-embedded individually.

    Returns [(tag, embedding_or_None), ...] aligned with `windows`.
    """
    piece = Piece.from_dict(ensure_parts(piece_dict))

    class _Single:
        pieces = None
        items = [(0, 0)]
        def __len__(self): return 1
        def __getitem__(self, _):
            return MidiDataset.collect_notes(
                MidiDataset, self.pieces[0].measures, self.pieces[0].name)

    ds = _Single()
    ds.pieces = [piece]
    graph_ds = MidiGraphDataset(base_dataset=ds,
                                p_mask_pitch=0.0, p_mask_dur=0.0, p_mask_pos=0.0)
    if len(graph_ds) == 0:
        return [(tag, None) for tag, _ in windows]

    data = graph_ds[0]
    if not hasattr(data, "midi_idx") or data.midi_idx is None:
        raise ValueError("graph has no midi_idx -- cannot map nodes back to windows")
    midi_idx_to_row = {idx: row for row, idx in enumerate(data.midi_idx.tolist())}

    batch = Batch.from_data_list([data]).to(DEVICE)
    with torch.no_grad():
        out = model._shared_step(batch, infer=True)
        h = out["h"]  # [N, D] -- one row per note, NOT pooled, kept as a torch
                        # tensor (not .cpu().numpy()'d here) so pool_embedding
                        # (a GlobalAttention nn.Module, when pool is not None)
                        # can consume it directly.

    results = []
    for tag, snippet in windows:
        rows = [midi_idx_to_row[n["midi_idx"]]
                for m in snippet["measures"] for n in m["notes"]
                if n.get("midi_idx") in midi_idx_to_row]
        results.append((tag, pool_embedding(h[rows], pool).cpu().numpy() if rows else None))
    return results


def get_embeddings_padded_context(model, piece_dict, windows, pad_beats=4.0, pool=None):
    """Encode each window with pad_beats of extra context on each side (one
    encoder pass PER WINDOW, like the original per-window baseline -- unlike
    get_embeddings_whole_piece's single whole-piece pass), then pool only the
    ORIGINAL window's node embeddings afterward, discarding the padding
    notes' own embeddings.

    This targets the same real problem get_embeddings_whole_piece was built
    for (a note near a small window's edge can't reach true neighbors just
    outside it, since the model's own edge-building -- build_candidates's
    clip_dbar=4 -- only connects notes within ~4 bars anyway) without that
    function's downside: whole-piece encoding also drags in tons of
    irrelevant far-away material with zero edge to anything in the window
    (confirmed to measurably dilute Intra-motif similarity for v8). Padding
    by exactly the model's own ~4-bar reach gives it exactly the context it
    was designed to use, bounded regardless of piece length -- never a
    piece-length graph, always window + 2*pad_beats at most.

    Returns [(tag, embedding_or_None), ...] aligned with `windows`.
    """
    results = []
    for tag, snippet in windows:
        start, end = window_span(snippet)
        padded = _snippet_for_span(piece_dict, start - pad_beats, end + pad_beats)
        if not any(m["notes"] for m in padded["measures"]):
            results.append((tag, None))
            continue

        piece = Piece.from_dict(ensure_parts(padded))

        class _Single:
            pieces = None
            items = [(0, 0)]
            def __len__(self): return 1
            def __getitem__(self, _):
                return MidiDataset.collect_notes(
                    MidiDataset, self.pieces[0].measures, self.pieces[0].name)

        ds = _Single()
        ds.pieces = [piece]
        graph_ds = MidiGraphDataset(base_dataset=ds,
                                    p_mask_pitch=0.0, p_mask_dur=0.0, p_mask_pos=0.0)
        if len(graph_ds) == 0:
            results.append((tag, None))
            continue

        data = graph_ds[0]
        if not hasattr(data, "midi_idx") or data.midi_idx is None:
            raise ValueError("graph has no midi_idx -- cannot map nodes back to the original window")
        midi_idx_to_row = {idx: row for row, idx in enumerate(data.midi_idx.tolist())}

        batch = Batch.from_data_list([data]).to(DEVICE)
        with torch.no_grad():
            out = model._shared_step(batch, infer=True)
            h = out["h"]   # kept as a torch tensor so pool_embedding can consume it

        window_midi_idx = {n["midi_idx"] for m in snippet["measures"] for n in m["notes"]}
        rows = [midi_idx_to_row[idx] for idx in window_midi_idx if idx in midi_idx_to_row]
        # pool=None reproduces the previous hardcoded h[rows].mean(axis=0) exactly
        # (see pool_embedding); pass load_pool's gate to match an attention-trained
        # checkpoint, so this is comparable to get_embeddings_whole_piece.
        results.append((tag, pool_embedding(h[rows], pool).cpu().numpy() if rows else None))
    return results


# ---------------------------------------------------------------------------
# URPattern data loading
# ---------------------------------------------------------------------------

GRACE_NOTE_DUR_THRESHOLD = 0.1  # fallback only, for pieces with no .mxl source -- see correct_note_timing_from_mxl


def correct_note_timing_from_mxl(d, piece_name):
    """The JSON's own "start"/"dur" fields are not always the true notated
    rhythm -- confirmed on Schoenberg op25 prelude mm.13-14, where straight
    32nd notes (should be dur=0.125) were encoded as dur=0.1667 (a 16th-note
    triplet value), and grace notes (true duration 0, isGrace=True in the
    real score) were given an arbitrary nonzero placeholder duration with no
    flag distinguishing them from a real short note (a genuine tuplet 32nd
    can ALSO land at ~0.0833 -- a duration threshold alone can't tell these
    apart, confirmed: it was wrongly deleting Schoenberg's real tuplet notes
    while correctly catching Mozart's real grace notes).

    Fix: for any piece with a .mxl source, parse the real score and, for
    each note, find its counterpart there (same pitch, closest onset time
    within the same measure+part) and overwrite start/dur with the TRUE
    notated values; flag true grace notes (real isGrace flag, not a
    duration guess) for removal. Never touches note identity, count, order,
    or midi_idx -- those have to stay exactly as they are, or every
    human-annotated motif label (keyed to midi_idx) desyncs from its note.
    A note with no confident match (measure-count mismatches DO happen --
    e.g. tied notes merged differently, or a genuinely missing measure
    number -- confirmed elsewhere in this piece) is left with its original
    JSON timing untouched rather than guessed at.

    Returns (corrected_d, grace_midi_indices, matched_count, total_count).
    Falls back to (d, set(), 0, 0) if no .mxl is available for this piece
    (caller should use GRACE_NOTE_DUR_THRESHOLD as a fallback in that case).

    Cached to disk per piece (keyed on the .mxl's mtime) -- music21 parsing
    a full score is expensive (confirmed: minutes, not seconds, on this
    filesystem), and this correction is 100% deterministic given the .mxl
    and JSON never change, so every call after the first one is a pure
    disk-I/O saving for something that was about to recompute an identical
    answer. Without this, a batch script that invokes load_piece() once per
    config (as all of ours do -- a fresh `python script.py` per window-size x
    checkpoint combo) reparses the same unchanging score dozens to hundreds
    of times in a single job.
    """
    mxl_path = os.path.join(URPATTERN_BASE, piece_name, piece_name + ".mxl")
    if not os.path.exists(mxl_path):
        return d, set(), 0, 0

    cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".mxl_cache")
    cache_path = os.path.join(cache_dir, f"{piece_name}.json")
    mxl_mtime = os.path.getmtime(mxl_path)
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            cache = json.load(f)
        if cache.get("mxl_mtime") == mxl_mtime:
            corrections = {int(k): v for k, v in cache["corrections"].items()}
            grace_indices = set(cache["grace_indices"])
            for m in d["measures"]:
                for n in m["notes"]:
                    if n["midi_idx"] in corrections:
                        n["start"], n["dur"] = corrections[n["midi_idx"]]
            return d, grace_indices, cache["n_matched"], cache["n_total"]

    import music21
    score = music21.converter.parse(mxl_path)
    # MusicXML represents a tied note as TWO separate <note> elements (one
    # per measure it spans), but the JSON represents it as ONE note with the
    # full combined duration -- matching by nearest-pitch-and-time against
    # the raw (un-stripped) score was silently truncating every tied note
    # down to just its first fragment's short duration (confirmed: Mozart
    # viola m.1, JSON dur=2.0 correctly spans the tie into m.2, was getting
    # overwritten to dur=1.0, the first fragment's own duration). stripTies()
    # merges each tie chain back into one note with the true combined
    # duration before we ever look at it, matching the JSON's own convention.
    score = score.stripTies()

    # Some pieces (confirmed on Mozart-ClarinetQuintet-K581-3: 130 real
    # measures vs. 125 in the JSON) have repeat-boundary phrase pickups
    # notated as a genuine pair of short measures in the real score (e.g.
    # measure 9 = 2 beats ending one phrase, measure 10 = 1 beat starting the
    # next), but the JSON transcription silently merges each such pair into
    # one full-length measure -- permanently shifting every subsequent
    # measure NUMBER out of sync between the JSON and the real score, which
    # breaks pure number-based matching for everything after the first
    # merged pair (confirmed: this is why K581-3 only matched 245/1454 notes,
    # 17%, while pieces without this pattern matched 100%).
    #
    # full_bar_dur: the piece's normal (non-pickup) measure length, taken as
    # the most common measure duration across the whole score.
    all_durs = [float(m.duration.quarterLength) for part in score.parts
                for m in part.getElementsByClass("Measure")]
    full_bar_dur = Counter(all_durs).most_common(1)[0][0] if all_durs else None
    MERGE_TOL = 0.05

    def _merge_short_pairs(measures):
        """Collapse adjacent (short, short) measure pairs whose durations sum
        to full_bar_dur into one virtual measure, matching how the JSON
        represents the same repeat-boundary pickup -- second measure's notes
        get their offsets shifted by the first measure's duration so they
        land correctly within the merged measure."""
        merged = []
        i = 0
        while i < len(measures):
            num, dur, notes = measures[i]
            if (full_bar_dur is not None and i + 1 < len(measures)
                    and dur < full_bar_dur - MERGE_TOL):
                num2, dur2, notes2 = measures[i + 1]
                if (dur2 < full_bar_dur - MERGE_TOL
                        and abs(dur + dur2 - full_bar_dur) <= MERGE_TOL):
                    shifted = [[off + dur, mp, mq, mg] for off, mp, mq, mg in notes2]
                    merged.append(notes + shifted)
                    i += 2
                    continue
            merged.append(notes)
            i += 1
        return merged

    grace_indices = set()
    corrections = {}
    n_matched = 0
    n_total = 0
    for part_idx, part in enumerate(score.parts):
        raw_measures = []
        for meas in part.getElementsByClass("Measure"):
            mxl_notes = []
            for n in meas.flatten().notes:
                for p in (n.pitches if n.isChord else [n.pitch]):
                    mxl_notes.append([float(n.offset), p.midi, float(n.duration.quarterLength), n.duration.isGrace])
            raw_measures.append((meas.number, float(meas.duration.quarterLength), mxl_notes))

        merged_notes_by_measure = _merge_short_pairs(raw_measures)
        if len(merged_notes_by_measure) == len(d["measures"]):
            # Merge resolved the count mismatch -- match positionally
            # (d["measures"] is already in ascending-num performance order).
            measure_pairs = list(zip(d["measures"], merged_notes_by_measure))
        else:
            # No mismatch (or merge didn't resolve it) -- fall back to the
            # original number-based match, unaffected by any of the above.
            measure_pairs = []
            for num, dur, mxl_notes in raw_measures:
                json_m = next((m for m in d["measures"] if m.get("num") == num), None)
                if json_m is not None:
                    measure_pairs.append((json_m, mxl_notes))

        for json_m, mxl_notes in measure_pairs:
            mxl_notes = list(mxl_notes)  # local copy -- gets mutated (marked used) below
            json_notes = [nn for nn in json_m["notes"] if nn.get("part", 0) == part_idx]
            n_total += len(json_notes)
            for jn in sorted(json_notes, key=lambda nn: nn.get("start", 0)):
                jstart, jpitch = jn.get("start", 0), jn["pitch"]
                best_i, best_d = None, None
                for i, (mo, mp, mq, mg) in enumerate(mxl_notes):
                    if mp is None or mp != jpitch:
                        continue
                    dist = abs(mo - jstart)
                    if best_d is None or dist < best_d:
                        best_d, best_i = dist, i
                if best_i is not None and best_d <= 0.5:
                    mo, mp, mq, mg = mxl_notes[best_i]
                    mxl_notes[best_i][1] = None  # mark used
                    n_matched += 1
                    if mg:
                        grace_indices.add(jn["midi_idx"])
                    else:
                        jn["start"] = mo
                        jn["dur"] = mq
                        corrections[jn["midi_idx"]] = [mo, mq]

    os.makedirs(cache_dir, exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump({
            "mxl_mtime": mxl_mtime,
            "corrections": corrections,
            "grace_indices": sorted(grace_indices),
            "n_matched": n_matched,
            "n_total": n_total,
        }, f)
    return d, grace_indices, n_matched, n_total


def load_piece(piece_name):
    path = os.path.join(URPATTERN_BASE, piece_name, piece_name + ".json")
    with open(path) as f:
        d = json.load(f)
    d, grace_indices, n_matched, n_total = correct_note_timing_from_mxl(d, piece_name)
    if n_total:
        print(f"  mxl timing correction ({piece_name}): matched {n_matched}/{n_total} notes, "
              f"{len(grace_indices)} true grace notes found")
    if grace_indices:
        for m in d["measures"]:
            m["notes"] = [n for n in m["notes"] if n["midi_idx"] not in grace_indices]
    elif d.get("keep_short_notes"):
        # 2026-11-17: BPS durations come straight from the score, so the 0.1-beat
        # fallback below would drop real 64th / 32nd-triplet notes (75 of them
        # annotated motif notes). Only true zero-duration grace notes are dropped.
        for m in d["measures"]:
            m["notes"] = [n for n in m["notes"] if n.get("dur", 1) > 0]
    else:
        for m in d["measures"]:
            m["notes"] = [n for n in m["notes"] if n.get("dur", 1) >= GRACE_NOTE_DUR_THRESHOLD]
    return d


UNANNOTATED_JSONL_DIR = os.path.join(EVAL_ROOT, "dataset/processed_jsonl_files")  # NOTE: not included in the bundle -- only used by load_unannotated_song, which the two blocked eval jobs never call
UNANNOTATED_DATASETS = {
    "bimmuda": "bimmuda_processed.jsonl",
    "pop909cl": "pop909cl_processed.jsonl",
    "cmad": "cmad_processed.jsonl",
    "urmp": "urmp_processed.jsonl",
}


def load_unannotated_song(dataset_name, index=None, name_contains=None):
    """Load one song from a large (unannotated) training-scale dataset's
    processed JSONL -- these have the SAME piece_dict schema load_piece
    returns (name/metadata/measures with the same note-dict shape), so all
    the existing windowing/embedding/plotting machinery works unchanged.
    There is no ground-truth motif annotation for these, unlike the small
    hand-annotated URPattern set -- no mxl timing correction or grace-note
    filtering is applied either, since these datasets have no .mxl source.

    Pass either `index` (0-based line number) or `name_contains` (substring
    match against the song's `name` field, returns the first match).
    """
    path = os.path.join(UNANNOTATED_JSONL_DIR, UNANNOTATED_DATASETS[dataset_name])
    with open(path) as f:
        for i, line in enumerate(f):
            if index is not None and i == index:
                return json.loads(line)
            if name_contains is not None and name_contains in line:
                return json.loads(line)
    raise ValueError(f"No matching song found in {dataset_name} (index={index}, name_contains={name_contains})")


def load_annotations(piece_name):
    """Return dict: midi_idx -> list of motif_label (int). Unannotated notes are
    simply absent (use .get(idx, []) at call sites).

    A note can legitimately belong to MORE THAN ONE motif -- elided/overlapping
    annotation rows are real and common (confirmed on Corelli-op3-1-2: 32 of 175
    annotated notes, 18%, are claimed by two different motif rows, e.g. a
    cadential figure that's simultaneously the tail of one phrase and the head
    of the next). The old version stored a single int and silently overwrote
    the first label with whichever row came later in the file, discarding real
    annotation data -- this returns every label a note was ever assigned to.
    """
    path = os.path.join(URPATTERN_BASE, piece_name, piece_name + "_ann.tsv")
    note_to_motif = defaultdict(list)
    with open(path) as f:
        for line in f:
            # rstrip only the newline here, not all whitespace -- str.strip() also
            # eats a trailing tab, which silently collapses a "label with an empty
            # index list" row (e.g. "2\t\n") down to just "2", losing the second
            # field entirely and crashing on parts[1] below (seen in
            # Schoenberg-op25-prelude_ann.tsv, which has two such rows).
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = line.split("\t")
            label = int(parts[0])
            if len(parts) < 2 or not parts[1].strip():
                continue  # annotation row with no note indices -- nothing to record
            indices = [int(x) for x in parts[1].split(",")]
            for idx in indices:
                note_to_motif[idx].append(label)
    return dict(note_to_motif)


def load_annotation_occurrences(piece_name):
    """Return list of (label, frozenset(midi_idx)) -- one entry per ROW of the
    raw _ann.tsv file, i.e. one entry per actual motif OCCURRENCE, unlike
    load_annotations() which flattens every row into a single midi_idx ->
    [labels] dict and loses which indices came from the same row (same
    occurrence). Two rows can share a label (two occurrences of the same
    motif class) -- that's expected and is exactly the case this preserves.
    Same file, same parsing edge cases (trailing-tab / empty-index-list rows)
    as load_annotations().
    """
    path = os.path.join(URPATTERN_BASE, piece_name, piece_name + "_ann.tsv")
    occurrences = []
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = line.split("\t")
            label = int(parts[0])
            if len(parts) < 2 or not parts[1].strip():
                continue
            indices = frozenset(int(x) for x in parts[1].split(","))
            occurrences.append((label, indices))
    return occurrences


def _note_lookup(piece_dict):
    """midi_idx -> (absolute_onset_beat, pitch). Single source of truth for
    building mir_eval.pattern's (onset, midi) tuples -- both true and
    discovered occurrences MUST derive their tuples from this same lookup,
    not from a window snippet's own (possibly independently-computed) start
    field, because mir_eval compares occurrences via exact tuple set
    intersection (see mir_eval.pattern._occurrence_intersection) -- the same
    physical note has to produce a bit-identical tuple in both, or it will
    never register as shared.
    """
    lookup = {}
    for m in piece_dict["measures"]:
        m_start = float(m["start"])
        for n in m["notes"]:
            lookup[n["midi_idx"]] = (m_start + float(n["start"]), float(n["pitch"]))
    return lookup


def true_patterns_for_mir_eval(piece_dict, piece_name):
    """Reference patterns in mir_eval.pattern format (see
    mir_eval.io.load_patterns's docstring): list of patterns, each a list of
    occurrences, each occurrence a list of (onset, midi) tuples. Groups
    load_annotation_occurrences() rows by label -- rows sharing a label are
    multiple occurrences of the same true pattern.
    """
    lookup = _note_lookup(piece_dict)
    by_label = defaultdict(list)
    for label, idx_set in load_annotation_occurrences(piece_name):
        occ = sorted(lookup[idx] for idx in idx_set if idx in lookup)
        if occ:
            by_label[label].append(occ)
    return list(by_label.values())


def discovered_patterns_for_mir_eval(piece_dict, window_snippets, cluster_labels):
    """Estimated patterns in mir_eval.pattern format, built on top of the
    EXISTING window-clustering pipeline (no boundary-detection redesign):
    each cluster is one discovered pattern, each clustered window is one
    occurrence of it, and an occurrence's notes are whatever notes fall
    inside that window's span. Note this means a discovered occurrence's
    boundaries are the window's fixed bar/beat span, not a boundary fit to
    the actual pattern -- expected to cap three-layer's score more than
    establishment/occurrence, which tolerate partial overlap better.
    Onset/pitch still come from _note_lookup(piece_dict), not the snippet's
    own fields -- see that function's docstring for why.
    """
    lookup = _note_lookup(piece_dict)
    by_cluster = defaultdict(list)
    for snippet, cluster_id in zip(window_snippets, cluster_labels):
        idx_set = {n["midi_idx"] for m in snippet["measures"] for n in m["notes"]}
        occ = sorted(lookup[idx] for idx in idx_set if idx in lookup)
        if occ:
            by_cluster[cluster_id].append(occ)
    return list(by_cluster.values())


def est_occ_thr_metrics(piece_dict, piece_name, window_snippets, cluster_labels):
    """Collins/Meredith establishment (est), occurrence (occ), and
    three-layer (thr) precision/recall/F1 -- via mir_eval.pattern, the
    standard reference implementation of these MIREX 2013 pattern-discovery
    metrics (same family BPS-motif's own Table 2 baselines use), not a
    from-scratch reimplementation. Returns None if either side has no
    patterns (e.g. an unannotated piece, or every window ended up singleton).
    """
    import mir_eval.pattern as mp
    ref = true_patterns_for_mir_eval(piece_dict, piece_name)
    est = discovered_patterns_for_mir_eval(piece_dict, window_snippets, cluster_labels)
    if not ref or not est:
        return None
    est_f, est_p, est_r = mp.establishment_FPR(ref, est)
    occ_f, occ_p, occ_r = mp.occurrence_FPR(ref, est)
    thr_f, thr_p, thr_r = mp.three_layer_FPR(ref, est)
    return {
        "establishment": {"precision": est_p, "recall": est_r, "f1": est_f},
        "occurrence":     {"precision": occ_p, "recall": occ_r, "f1": occ_f},
        "three_layer":    {"precision": thr_p, "recall": thr_r, "f1": thr_f},
    }


def _parse_beat_len_arg(s):
    """argparse type for --beat_len/--beat_step: 'auto' stays a string
    (resolved later, once the piece is loaded, via dominant_measure_dur),
    anything else parses as a float."""
    return s if s == "auto" else float(s)


def dominant_measure_dur(piece_dict):
    """The piece's most common measure duration (quarter-note-equivalent
    beats) -- used as the true "1 bar" beat_len for sliding-bar windows
    instead of a value someone has to hand-pick per piece (which is exactly
    how Bach/Debussy/Corelli/Schoenberg all ended up with manually-set 3.0 or
    4.0 values scattered across sbatch scripts -- correct for those specific
    pieces because someone checked, but silently wrong for a future piece
    if nobody remembers to). Doesn't handle a piece with a genuine mid-piece
    meter change (Mozart's 3/4->4/4 switch, for one) perfectly -- it'll pick
    whichever duration is most common overall -- but that's the same
    single-global-beat_len limitation make_beat_windows already has; this
    just removes the need to hand-derive the right number."""
    durs = Counter(round(float(m.get("dur", 4)), 6) for m in piece_dict["measures"])
    return durs.most_common(1)[0][0]


def drop_pickup_measure(piece_dict, threshold=0.5):
    """Returns a piece_dict with a leading pickup/anacrusis measure removed.
    Detects it by LEADING REST FRACTION: if every part is silent for more
    than `threshold` of measure 1's own duration before its first note
    begins, that measure is a pickup. (An earlier version compared measure 1's
    `dur` field against the piece's typical measure duration, mirroring
    dataset.py's _first_full_measure -- but that fails whenever the pickup is
    encoded as a full-length measure with a leading rest rather than a
    genuinely shortened bar, e.g. Bach-CelloSuite1-3Courante: measure 1's
    `dur` is a normal 3.0 beats, just silent until beat 2.5. Checking the
    actual rest fraction catches that case.)

    Applied once, up front, as the default starting point for windows AND
    true_motif_runs, so the model-cluster grid and the true-motif row agree
    on where real content begins -- otherwise the model grid swallows the
    pickup into its first window (which then shows a real color) while the
    true-motif row shows it separately (as grey/unannotated), making the two
    rows look staggered by the pickup's duration. Measure `num` values are
    untouched (they're intrinsic per-measure, not positional), so axis
    labels stay correct.
    """
    measures = piece_dict["measures"]
    if len(measures) < 2:
        return piece_dict
    first = measures[0]
    dur = float(first.get("dur", 0))
    notes = first["notes"]
    if dur <= 0 or not notes:
        return piece_dict
    first_note_start = min(float(n["start"]) for n in notes)
    if first_note_start / dur > threshold:
        return {**piece_dict, "measures": measures[1:]}
    return piece_dict


def make_windows(piece_dict, bar_len=1, step=None):
    """Bar windows from a URPattern piece dict. step defaults to bar_len (non-overlapping).
    Returns (measure_num, snippet) using the score's 1-indexed measure numbers."""
    measures = piece_dict["measures"]
    n = len(measures)
    s = step if step is not None else bar_len
    windows = []
    for i in range(0, n - bar_len + 1, s):
        window_measures = measures[i: i + bar_len]
        if not any(m["notes"] for m in window_measures):
            continue
        measure_num = window_measures[0].get("num", i + 1)
        snippet = {
            "name": piece_dict["name"],
            "metadata": {
                "bar_len": bar_len,
                "window_index": i,
            },
            "measures": window_measures,
        }
        windows.append((measure_num, snippet))
    return windows


def make_beat_windows(piece_dict, beat_len=1.0, step=None, start_time=None):
    """Quarter-note-level windows. beat_len and step are in quarter note units.
    Note starts are relative to their measure; we convert to absolute time.
    Returns (label_str, snippet) where label_str is e.g. 't3.0'.

    start_time: absolute time to begin the sliding grid at. Defaults to the
    earliest note's own start time, which for a piece with a pickup/anacrusis
    measure lands the first window ON the pickup note rather than on a clean
    downbeat -- pass e.g. the start time of the first full measure to align
    the grid there instead and let the pickup fall outside any window.
    """
    if step is None:
        step = beat_len

    # collect all notes with absolute start times
    all_notes = []
    for m in piece_dict["measures"]:
        m_start = float(m["start"])
        for n in m["notes"]:
            abs_start = m_start + float(n["start"])
            all_notes.append({**n, "_abs_start": abs_start, "_m_num": m.get("num", 1)})

    if not all_notes:
        return []

    t_min = start_time if start_time is not None else min(n["_abs_start"] for n in all_notes)
    t_max = max(n["_abs_start"] for n in all_notes)

    windows = []
    t = t_min
    while t <= t_max:
        t_end = t + beat_len
        window_notes = [n for n in all_notes if t <= n["_abs_start"] < t_end]
        if len(window_notes) < 2:
            t += step
            continue

        # build a synthetic single-measure snippet
        synthetic_measure = {
            "start": t,
            "dur": beat_len,
            "num": int(t),
            "notes": [{k: v for k, v in n.items() if not k.startswith("_")}
                      for n in window_notes],
        }
        # make note starts relative to window start
        for note in synthetic_measure["notes"]:
            note["start"] = note["_abs_start"] - t if "_abs_start" in note else note["start"]
        # clean up temp keys
        for note in synthetic_measure["notes"]:
            note.pop("_abs_start", None)
            note.pop("_m_num", None)

        snippet = {
            "name": piece_dict["name"],
            "metadata": {"beat_len": beat_len, "t_start": t},
            "measures": [synthetic_measure],
        }
        windows.append((f"t{t:.1f}", snippet))
        t += step

    return windows


def make_note_count_windows(piece_dict, n_notes=4, step=None):
    """Windows sliced by a fixed NUMBER OF NOTES rather than a fixed time
    span (contrast with make_beat_windows). Groups every n_notes consecutive
    notes (sorted by absolute onset time across all parts) into one window,
    regardless of how much real time they span -- a dense passage produces a
    short window, a sparse one a long window. Arguably closer to how a motif
    is actually defined (a specific sequence of notes) than a fixed time
    span is, where the same span can contain very different amounts of
    musical content depending on note density.

    Returns (label_str, snippet) where label_str is e.g. 'n0' (window start
    index into the piece's note sequence). snippet has no "beat_len" in its
    metadata (unlike make_beat_windows), so window_span() falls back to its
    measures[0]/measures[-1]-based branch -- works correctly unmodified.
    """
    if step is None:
        step = n_notes

    all_notes = []
    for m in piece_dict["measures"]:
        m_start = float(m["start"])
        for n in m["notes"]:
            abs_start = m_start + float(n["start"])
            all_notes.append({**n, "_abs_start": abs_start})
    all_notes.sort(key=lambda n: (n["_abs_start"], n.get("part", 0)))

    if len(all_notes) < n_notes:
        return []

    windows = []
    for i in range(0, len(all_notes) - n_notes + 1, step):
        window_notes = all_notes[i:i + n_notes]
        t_start = window_notes[0]["_abs_start"]
        t_end = max(n["_abs_start"] + float(n.get("dur", 0.0)) for n in window_notes)

        notes_out = []
        for n in window_notes:
            note = {k: v for k, v in n.items() if not k.startswith("_")}
            note["start"] = n["_abs_start"] - t_start
            notes_out.append(note)

        synthetic_measure = {
            "start": t_start,
            "dur": t_end - t_start,
            "num": int(t_start),
            "notes": notes_out,
        }
        snippet = {
            "name": piece_dict["name"],
            "metadata": {"n_notes": n_notes, "window_index": i},
            "measures": [synthetic_measure],
        }
        windows.append((f"n{i}", snippet))

    return windows


def window_span(snippet):
    """(start_beat, end_beat) for a window snippet from make_windows or
    make_beat_windows -- used by plot_pattern_timeline to draw each window at
    its real position instead of a fixed-width adjacent cell."""
    meta = snippet.get("metadata", {})
    if "beat_len" in meta:
        return meta["t_start"], meta["t_start"] + meta["beat_len"]
    measures = snippet["measures"]
    return float(measures[0]["start"]), float(measures[-1]["start"]) + float(measures[-1]["dur"])


def make_beat_windows_meter_aware(piece_dict, n_bars=1, step_beats=None, denominator=4,
                                   windower=None, beats_per_window=None, **windower_kwargs):
    """Same idea as make_beat_windows with beat_len = n_bars measures, but
    handles a piece with a genuine mid-piece meter change correctly. A
    single global beat_len for "n_bars" assumes one constant beats-per-bar
    for the WHOLE piece -- confirmed wrong for Mozart K465 (3/4 for the
    first 22/55 measures, then 4/4 -- about 40% of the piece silently
    windowed at the wrong bar length otherwise). Detects each meter section
    via detect_time_sig_changes and windows each section separately with
    its own correct beat_len, then concatenates.

    windower: the windowing function to call per section, defaults to
    make_beat_windows; pass e.g. urpattern_eval_concatenated.py's
    make_beat_windows_min_notes to get its min_notes floor too (any extra
    kwargs are forwarded via windower_kwargs).

    beats_per_window: if given, windows are sized to this many REAL beats
    (in the piece's own notated meter) instead of n_bars-many full bars --
    e.g. beats_per_window=1.0 gives genuine 1-beat windows even for a 3/8
    piece (where a "bar" is 3 beats), matching the beat_len=1.0/2.0
    convention used elsewhere in the eval pipeline. When set, n_bars/
    numerator are ignored for sizing (only used to build the per-section
    boundaries).

    denominator matters beyond just picking the right "N/denominator" label:
    `numerator` from detect_time_sig_changes counts beats in THAT
    denominator's units (e.g. 3 eighth-note beats for 3/8), but
    piece_dict's own start/dur fields are always in quarter-note-equivalent
    units -- confirmed on Bach-wtc2f15 (3/8, dur=1.5/measure): using
    numerator directly as beat_len (the original code here) produced
    beat_len=3, i.e. 2 full measures per "1-beat" window, when the real
    1-beat-per-measure length is 1.5. Rescaling by (4.0/denominator)
    converts the numerator's beat unit into quarter-note-equivalent units
    matching the rest of the pipeline; for denominator=4 this is a no-op
    (4.0/4=1), which is why Mozart K465's 3/4-then-4/4 case worked already.
    """
    if windower is None:
        windower = make_beat_windows
    from voice_extraction import detect_time_sig_changes
    changes = detect_time_sig_changes(piece_dict, denominator=denominator)
    measures = piece_dict["measures"]
    windows = []
    for i, (start_beat, ts) in enumerate(changes):
        numerator = int(ts.split("/")[0])
        if beats_per_window is not None:
            beat_len = beats_per_window * (4.0 / denominator)
        else:
            beat_len = n_bars * numerator * (4.0 / denominator)
        step = step_beats if step_beats is not None else beat_len
        end_beat = changes[i + 1][0] if i + 1 < len(changes) else float("inf")
        section_measures = [m for m in measures if start_beat <= m["start"] < end_beat]
        if not section_measures:
            continue
        section_piece = {**piece_dict, "measures": section_measures}
        windows.extend(windower(section_piece, beat_len=beat_len, step=step, start_time=start_beat,
                                 **windower_kwargs))
    return windows


def expected_beat_grid(piece_dict, beat_len=1.0, step=None, start_time=None):
    """Same time grid as make_beat_windows, but WITHOUT dropping the <2-note
    sparse windows -- returns every 'tX.X' label that would exist if no window
    were skipped. Used to backfill gaps in the pattern map so the plotted
    strip's horizontal extent reflects real elapsed time instead of silently
    compressing over skipped beats."""
    if step is None:
        step = beat_len
    all_starts = []
    for m in piece_dict["measures"]:
        m_start = float(m["start"])
        for n in m["notes"]:
            all_starts.append(m_start + float(n["start"]))
    if not all_starts:
        return []
    t_min = start_time if start_time is not None else min(all_starts)
    t_max = max(all_starts)
    labels = []
    t = t_min
    while t <= t_max:
        labels.append(f"t{t:.1f}")
        t += step
    return labels


def dominant_motif(window_snippet, note_to_motif, min_fraction=0.3):
    """For a window, find the motif label covering the most notes.
    Returns label int or -1 if no motif covers min_fraction of notes.

    For polyphonic windows this blends ALL parts' notes into one vote, which can
    hide a real motif in a minority voice behind unrelated majority-voice material,
    or blend two simultaneously-different motifs into one misleading label. Kept
    for backward-compat display (the pattern map / table show one label per window
    for readability) -- see dominant_motifs_per_part for the part-aware version
    actually used for intra/inter-motif similarity scoring.
    """
    counts = defaultdict(int)
    total = 0
    for m in window_snippet["measures"]:
        for n in m["notes"]:
            total += 1
            for label in note_to_motif.get(n["midi_idx"], []):
                counts[label] += 1
    if not counts or total == 0:
        return -1
    best_label = max(counts, key=counts.get)
    if counts[best_label] / total < min_fraction:
        return -1
    return best_label


def motif_label_set(window_snippet, note_to_motif, min_fraction=0.3):
    """Like dominant_motif, but SET-valued, for a window that's ALREADY
    single-voice by construction (e.g. one of voice_extraction.py's split
    streams) -- no per-part grouping needed, unlike dominant_motifs_per_part.
    Returns the set of labels each covering >= min_fraction of the window's
    notes, independently (can have zero, one, or several members if the
    window's motifs overlap)."""
    counts = defaultdict(int)
    total = 0
    for m in window_snippet["measures"]:
        for n in m["notes"]:
            total += 1
            for label in note_to_motif.get(n["midi_idx"], []):
                counts[label] += 1
    if not counts or total == 0:
        return set()
    return {label for label, cnt in counts.items() if cnt / total >= min_fraction}


def label_omission_reason(window_snippet, note_to_motif, min_fraction=0.3):
    """Diagnostic companion to dominant_motif -- classifies WHY a window got -1,
    since "unannotated" currently lumps together two very different cases:
    a window with genuinely zero annotated notes (outside any labeled motif
    region), vs. a boundary/mixed window that straddles two+ motifs closely
    enough that neither reaches min_fraction. Ties (equal note counts for two
    labels) are NOT flagged specially -- max(counts, key=counts.get) silently
    picks whichever label was inserted first, i.e. whichever motif's notes
    occur earlier in the window -- so a genuine 50/50 split is invisible here
    and looks identical to a clean majority.
    """
    counts = defaultdict(int)
    total = 0
    for m in window_snippet["measures"]:
        for n in m["notes"]:
            total += 1
            for label in note_to_motif.get(n["midi_idx"], []):
                counts[label] += 1
    if not counts or total == 0:
        return "no_annotations"
    best_label = max(counts, key=counts.get)
    if counts[best_label] / total < min_fraction:
        return "below_min_fraction"
    return "labeled"


def dominant_motifs_per_part(window_snippet, note_to_motif, min_fraction=0.3):
    """Like dominant_motif, but computed separately for each voice/part present in
    the window, and SET-valued rather than single-majority-vote -- a window can
    legitimately carry more than one true label for the same part, since a note
    can belong to more than one motif (elided/overlapping annotation rows are
    real, see load_annotations). Each label's presence is judged independently
    against min_fraction (not competing against other labels for "dominance"),
    so a boundary window that's 40% motif A and 35% motif B keeps BOTH instead
    of arbitrarily picking A and discarding B.

    The model's embedding is still of the WHOLE polyphonic window (all parts,
    full graph) -- only the ground-truth label becomes part-aware, so a window
    with parts playing different motifs isn't scored against a misleading single
    label, and a motif that recurs in a different instrument later still counts
    as a legitimate match (see evaluate()'s pooling across parts).

    Returns dict: {part_id: set(motif_label, ...)} for parts with at least one
    label meeting min_fraction. Parts with no valid label are omitted (not
    included as -1 or {}), since there's nothing to compare for them.
    """
    counts_by_part = defaultdict(lambda: defaultdict(int))
    totals_by_part = defaultdict(int)
    for m in window_snippet["measures"]:
        for n in m["notes"]:
            part = n.get("part", 0)
            totals_by_part[part] += 1
            for label in note_to_motif.get(n["midi_idx"], []):
                counts_by_part[part][label] += 1

    result = {}
    for part, total in totals_by_part.items():
        counts = counts_by_part.get(part, {})
        if not counts or total == 0:
            continue
        label_set = {label for label, cnt in counts.items() if cnt / total >= min_fraction}
        if label_set:
            result[part] = label_set
    return result


# ---------------------------------------------------------------------------
# Overlapping-window pooling (computation-level alternative to
# majority_vote_cluster_runs, which only fixes the DISPLAY)
# ---------------------------------------------------------------------------

def pool_overlapping_embeddings(window_spans, embeddings):
    """For sliding-window configs, average the embeddings of every window
    covering each moment in time into non-overlapping merged intervals,
    instead of clustering each raw overlapping window separately and
    reconciling the result after the fact. This changes the actual
    similarity/clustering computation (Gap/ARI/pairwise), unlike
    majority_vote_cluster_runs which only changes how an already-computed
    clustering is drawn.

    Returns (pooled_spans, pooled_embeddings, pooled_indices) where
    pooled_indices[i] is the list of original window indices averaged into
    pooled window i -- callers use this to re-derive ground truth for the
    pooled interval (see _snippet_for_span) rather than reusing the
    original per-window motif_labels, which were themselves already a
    window-grid-quantized approximation.
    """
    boundaries = sorted(set(t for s, e in window_spans for t in (s, e)))
    pooled_spans, pooled_embeddings, pooled_indices = [], [], []
    for a, b in zip(boundaries, boundaries[1:]):
        if b <= a:
            continue
        mid = (a + b) / 2
        covering = [i for i, (s, e) in enumerate(window_spans) if s <= mid < e]
        if not covering:
            continue
        pooled_spans.append((a, b))
        pooled_embeddings.append(np.mean([embeddings[i] for i in covering], axis=0))
        pooled_indices.append(covering)
    return pooled_spans, np.array(pooled_embeddings), pooled_indices


def _snippet_for_span(piece_dict, start, end):
    """Build a synthetic multi-measure snippet containing every note whose
    absolute onset falls in [start, end) -- used both to compute
    ground-truth labels for a pooled interval (via dominant_motif/
    dominant_motifs_per_part/motif_label_set) and to actually ENCODE that
    span (get_embeddings_padded_context, motif_multiscale.py, and
    urpattern_eval_concatenated.py's padded note-level test all feed the
    result straight into the graph builder).

    Chunks the span into consecutive SUB_MEASURE_BEATS-long synthetic
    measures (not one giant measure) -- packing an arbitrarily wide span
    into a single measure previously gave every note the same bar_local
    (mnum - mnum.min() == 0 for everyone, since there was only one mnum) and
    let within-measure position silently clamp at 6.0 beats (build_candidates'
    pos quantization), so any note beyond 6 beats into a wide span collapsed
    onto the SAME clamped pos as every other far note -- spuriously marking
    huge numbers of unrelated notes as "vertical" (exactly simultaneous) to
    each other. Confirmed responsible for a padded-context note-level test
    landing at ARI~0.01 regardless of input, instead of the ~0.1-0.2 whole-
    piece encoding gives for the same piece. SUB_MEASURE_BEATS=4.0 stays
    safely under that 6-beat clamp regardless of how wide the requested span
    is, and bar_local now increments properly across the span instead of
    being stuck at 0 for every note.
    """
    SUB_MEASURE_BEATS = 4.0
    all_notes = []
    for m in piece_dict["measures"]:
        m_start = float(m["start"])
        for n in m["notes"]:
            abs_start = m_start + float(n["start"])
            if start <= abs_start < end:
                all_notes.append({**n, "_abs_start": abs_start})

    measures = []
    n_chunks = max(1, int((end - start) // SUB_MEASURE_BEATS) + 1)
    for i in range(n_chunks):
        chunk_start = start + i * SUB_MEASURE_BEATS
        chunk_end = min(chunk_start + SUB_MEASURE_BEATS, end)
        chunk_notes = [
            {**{k: v for k, v in n.items() if k != "_abs_start"},
             "start": n["_abs_start"] - chunk_start}
            for n in all_notes if chunk_start <= n["_abs_start"] < chunk_end
        ]
        measures.append({"start": chunk_start, "dur": chunk_end - chunk_start,
                          "num": i + 1, "notes": chunk_notes})

    return {
        "name": piece_dict["name"],
        "metadata": {"t_start": start, "beat_len": end - start},
        "measures": measures,
    }


# ---------------------------------------------------------------------------
# Similarity + clustering
# ---------------------------------------------------------------------------

def score_against_truth(occurrences, span_key, true_runs):
    """Mean best-match IoU (intersection over union) of each occurrence's
    span against whichever true motif run it overlaps most -- 0 if it
    overlaps nothing. A direct, label-agnostic measure of how tightly a
    span matches the real annotated boundary (unlike the pairwise-cluster
    P/R/F1 used elsewhere, this doesn't care about cluster identity at
    all, just span geometry). Lives here (not in urpattern_boundary_refine,
    where it originated) so both that module and motif_multiscale.py can
    use it without an import cycle (motif_multiscale is itself a dependency
    of urpattern_boundary_refine)."""
    if not occurrences or not true_runs:
        return float("nan")
    ious = []
    for occ in occurrences:
        s, e = occ[span_key]
        best_iou = 0.0
        for ts, te, _ in true_runs:
            inter = max(0.0, min(e, te) - max(s, ts))
            if inter <= 0:
                continue
            union = max(e, te) - min(s, ts)
            best_iou = max(best_iou, inter / union if union > 0 else 0.0)
        ious.append(best_iou)
    return float(np.mean(ious))


def cosine_sim_matrix(embeddings):
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-10
    normed = embeddings / norms
    return normed @ normed.T


def _parse_threshold_arg(s):
    """argparse type for --threshold: 'auto'/'silhouette' stay strings
    (resolved per checkpoint from that run's own similarity matrix via
    auto_threshold/silhouette_threshold), anything else parses as a float."""
    return s if s in ("auto", "silhouette") else float(s)


def auto_threshold(sim_matrix):
    """Pick a clustering threshold from the shape of THIS piece/part's own
    similarity distribution (Otsu's method: the cutoff that best splits the
    off-diagonal pairwise similarities into two groups by maximizing
    between-group variance) -- never touches the true motif labels, unlike
    calibrating from intra/inter/Gap/ARI, which would be circular (tuning
    against the ground truth, then grading against that same ground truth).

    Motivation: a single fixed --threshold applied identically across every
    piece is naturally going to land well inside one piece's similarity
    range and awkwardly close to another's, since we've directly measured
    that intra/inter scales differ a lot by piece (Bach ~0.15-0.32, Corelli
    ~0.10-0.26, Debussy ~0.13-0.37) -- that's not a Corelli/Mozart-specific
    problem, it's what a fixed cutoff does to any set of differently-scaled
    distributions. This adapts per-piece/part automatically from the
    embeddings alone.
    """
    n = sim_matrix.shape[0]
    iu = np.triu_indices(n, k=1)
    values = sim_matrix[iu]
    if len(values) < 4 or np.allclose(values, values[0]):
        return float(np.median(values)) if len(values) else 0.10

    hist, bin_edges = np.histogram(values, bins=min(256, len(values)))
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    weight1 = np.cumsum(hist).astype(float)
    weight2 = (np.cumsum(hist[::-1])[::-1]).astype(float)
    csum = np.cumsum(hist * bin_centers)
    mean1 = np.divide(csum, weight1, out=np.zeros_like(csum), where=weight1 > 0)
    csum2 = np.cumsum((hist * bin_centers)[::-1])[::-1]
    mean2 = np.divide(csum2, weight2, out=np.zeros_like(csum2), where=weight2 > 0)
    between_var = weight1[:-1] * weight2[1:] * (mean1[:-1] - mean2[1:]) ** 2
    if not len(between_var) or not np.any(np.isfinite(between_var)):
        return float(np.median(values))
    idx = int(np.nanargmax(between_var))
    return float(bin_centers[idx])


def silhouette_threshold(sim_matrix, n_candidates=40, linkage_method="average"):
    """Pick a clustering threshold by sweeping candidates and keeping the one
    whose RESULTING CLUSTERING scores best on silhouette (mean, over all
    points, of (b-a)/max(a,b) where a=mean intra-cluster distance,
    b=mean nearest-other-cluster distance) -- unlike auto_threshold (Otsu),
    which only looks at the 1D histogram of pairwise similarity VALUES and
    is blind to how many clusters a given cutoff actually produces, this
    directly scores cluster quality/separation. Still fully unsupervised
    (never touches true motif labels, same as auto_threshold) -- it's an
    alternative unsupervised criterion, not a supervised one.

    Motivated by a real observed failure: Otsu can pick a cutoff that
    collapses a piece with several genuinely distinct motifs down into just
    2 coarse clusters, because the 1D value histogram alone doesn't
    penalize that -- pairwise recall inflates from the larger merged
    clusters while precision stays flat (more pairs land "same cluster",
    a chunk of them correctly since the clusters are big, but not because
    the clustering got more discriminating). Silhouette directly penalizes
    exactly this: an ill-fitting 2-cluster split (most points far from
    their own cluster's mean, relative to the nearest other cluster) scores
    worse than a genuinely well-separated multi-cluster split, if the
    underlying similarity structure actually supports one.

    Returns the best threshold found, same contract as auto_threshold (call
    cluster_windows(sim_matrix, threshold) separately after)-- falls back to
    auto_threshold's Otsu pick if no candidate produces a valid (2 <=
    n_clusters < n_samples) clustering to score.
    """
    n = sim_matrix.shape[0]
    iu = np.triu_indices(n, k=1)
    values = sim_matrix[iu]
    if len(values) < 4 or np.allclose(values, values[0]):
        return auto_threshold(sim_matrix)

    dist = np.clip(1.0 - sim_matrix, 0, None)
    np.fill_diagonal(dist, 0)

    lo, hi = float(values.min()), float(values.max())
    candidates = np.linspace(lo, hi, n_candidates)

    best_score, best_threshold = -1.0, None
    for t in candidates:
        labels = cluster_windows(sim_matrix, float(t), linkage_method=linkage_method)
        n_clusters = len(set(labels))
        if n_clusters < 2 or n_clusters >= n:
            continue  # silhouette undefined/degenerate outside this range
        score = silhouette_score(dist, labels, metric="precomputed")
        if score > best_score:
            best_score, best_threshold = score, float(t)

    if best_threshold is None:
        return auto_threshold(sim_matrix)
    return best_threshold


def pick_threshold(sim_matrix):
    """2026-10-27: every discovery script (encoding_context_compare.py,
    baseline_m2bert.py, baseline_moemb.py) called auto_threshold (Otsu)
    directly and unconditionally -- silhouette_threshold existed but was
    never wired into any of them, despite its own docstring describing
    exactly the failure mode suspected on BPS (many genuinely distinct
    motifs per piece collapsed into too few clusters by Otsu's 1D-histogram
    cutoff, which is blind to how many clusters a given cutoff produces).
    DISCOVERY_THRESHOLD_FN=silhouette switches every one of those three call
    sites at once; unset (default "auto") reproduces every prior run exactly."""
    fn = os.environ.get("DISCOVERY_THRESHOLD_FN", "auto")
    if fn == "silhouette":
        return silhouette_threshold(sim_matrix)
    if fn != "auto":
        raise ValueError(f"DISCOVERY_THRESHOLD_FN must be 'auto' or 'silhouette', got {fn!r}")
    return auto_threshold(sim_matrix)


def cluster_windows(sim_matrix, threshold, linkage_method="average"):
    """linkage_method: passed straight to scipy.cluster.hierarchy.linkage --
    'average' (default, used by every run so far), 'complete' (merge only
    when the FARTHEST pair between two clusters is close -- tends to
    produce tighter, more numerous clusters than average, since one
    dissimilar pair blocks a merge that average linkage's whole-cluster
    mean would still allow), or 'ward' (minimizes within-cluster variance --
    technically defined for Euclidean distance, not the cosine-derived
    distance used here, so treat it as an empirical alternative to try, not
    a theoretically ideal choice for this data)."""
    dist = np.clip(1.0 - sim_matrix, 0, None)
    np.fill_diagonal(dist, 0)
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method=linkage_method)
    labels = fcluster(Z, t=1.0 - threshold, criterion="distance")
    return labels


def affinity_propagation_cluster(sim_matrix, preference=None):
    """Cluster via message-passing (sklearn's AffinityPropagation) directly
    on the similarity matrix -- no distance threshold AND no cluster count
    to pick, unlike cluster_windows()'s linkage methods. Every point sends
    a "responsibility" message to each candidate exemplar (how well-suited
    is this candidate to represent me, vs. my next-best alternative) and
    receives back an "availability" message (how much support does this
    candidate already have from other points); iterated until convergence.
    Points that end up preferring themselves become exemplars (cluster
    centers); everyone else attaches to whichever exemplar they settled on.
    The number of clusters emerges from this process rather than being
    fixed in advance -- see the conversation for the full mechanism.

    NOT fully parameter-free: `preference` (default None -> sklearn's own
    default, the median of all pairwise similarities) biases how willing a
    point is to nominate itself -- higher preference means more points
    self-select, i.e. more clusters. A real knob, just a differently-shaped
    one than a merge threshold (a self-bias, not a pairwise cutoff).

    sim_matrix is passed as-is (affinity='precomputed' expects a
    SIMILARITY matrix, higher = more similar -- unlike cluster_windows, no
    1-minus-similarity distance conversion needed here).

    Returns 1-indexed cluster labels, matching cluster_windows/fcluster's
    convention for consistency with the rest of the reporting code
    (cosmetic only -- nothing downstream depends on labels starting at a
    particular number).
    """
    from sklearn.cluster import AffinityPropagation
    ap = AffinityPropagation(affinity="precomputed", preference=preference, random_state=0)
    labels = ap.fit_predict(sim_matrix)
    return labels + 1


def pairwise_classification_metrics(true_labels, pred_labels):
    """Precision/recall/F1 for the binary "same pattern" relation over every
    pair of (labeled) windows -- ARI already scores this same pairwise
    same/different agreement, but folds it into one chance-corrected number.
    This decomposes it into an interpretable pair-level breakdown instead:
      - precision: of all pairs the model put in the same cluster, how many
        are actually the same true motif (false positives = the model lumped
        unrelated windows together)
      - recall: of all pairs that truly are the same motif, how many did the
        model actually cluster together (false negatives = the model
        fragmented a real motif into separate clusters)
    """
    tp = fp = fn = tn = 0
    n = len(true_labels)
    for i in range(n):
        for j in range(i + 1, n):
            true_same = true_labels[i] == true_labels[j]
            pred_same = pred_labels[i] == pred_labels[j]
            if true_same and pred_same:
                tp += 1
            elif pred_same:
                fp += 1
            elif true_same:
                fn += 1
            else:
                tn += 1
    precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    recall = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else float("nan"))
    return {"precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def pairwise_classification_metrics_multilabel(label_sets, pred_labels, indices):
    """Same precision/recall/F1 as pairwise_classification_metrics, but for
    windows with multi-label (ambiguous/elided) true motifs -- "true same" is
    label_sets[i] & label_sets[j] (do they share ANY true motif) instead of
    exact equality. This is the same set-intersection rule Gap/Intra/Inter
    already use, just extended to precision/recall. Restricting ARI itself to
    single-labeled windows is unavoidable (true ARI assumes a strict
    partition), but pairwise agreement has no such requirement -- excluding
    every ambiguous window from pairwise/retrieval was throwing away real
    signal for no structural reason, just because the ARI half of the block
    needed it excluded.

    indices: which windows (into label_sets/pred_labels) to include -- any
    window with a non-empty label_set, not just single-labeled ones.
    """
    labeled = [i for i in indices if label_sets[i]]
    tp = fp = fn = tn = 0
    for a in range(len(labeled)):
        for b in range(a + 1, len(labeled)):
            i, j = labeled[a], labeled[b]
            true_same = bool(label_sets[i] & label_sets[j])
            pred_same = pred_labels[i] == pred_labels[j]
            if true_same and pred_same:
                tp += 1
            elif pred_same:
                fp += 1
            elif true_same:
                fn += 1
            else:
                tn += 1
    precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    recall = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else float("nan"))
    return {"precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def retrieval_metrics_multilabel(label_sets, cluster_labels, indices):
    """Same idea as retrieval_metrics, but a labeled window contributes to
    EVERY motif in its label_set (a 2-label window counts toward both
    motifs' totals and both motifs' cluster-overlap counts) instead of
    requiring exactly one true label."""
    labeled = [i for i in indices if label_sets[i]]
    true_motifs = sorted(set().union(*(label_sets[i] for i in labeled))) if labeled else []
    k = len(true_motifs)
    if k == 0:
        return [], 0, 0

    motif_totals = Counter()
    cluster_sizes = Counter(cluster_labels[i] for i in labeled)
    cluster_motif_overlap = defaultdict(Counter)
    for i in labeled:
        for motif in label_sets[i]:
            motif_totals[motif] += 1
            cluster_motif_overlap[cluster_labels[i]][motif] += 1

    ranked_clusters = sorted(cluster_sizes.keys(), key=lambda c: -cluster_sizes[c])

    rows = []
    claimed_motifs = set()
    for rank, c in enumerate(ranked_clusters[:k], start=1):
        overlap = cluster_motif_overlap.get(c, {})
        if overlap:
            best_motif, best_count = max(overlap.items(), key=lambda kv: kv[1])
            total_labeled_in_cluster = sum(overlap.values())
            precision = best_count / total_labeled_in_cluster
            recall = best_count / motif_totals[best_motif]
            newly_matched = best_motif not in claimed_motifs
            claimed_motifs.add(best_motif)
        else:
            best_motif, precision, recall, newly_matched = None, float("nan"), float("nan"), False
        rows.append({"rank": rank, "cluster": c, "size": cluster_sizes[c],
                      "matched_motif": best_motif, "precision": precision,
                      "recall": recall, "new_motif": newly_matched})
    return rows, len(claimed_motifs), k


def retrieval_metrics(motif_labels, cluster_labels):
    """Rank the model's discovered clusters by size (biggest = most "confident"
    recurring pattern), take the top-K where K = number of true motifs, and
    for each check (a) does it actually correspond to a real annotated motif,
    and (b) if so, does it capture ALL of that motif's occurrences or only
    some (i.e. precision and recall of that single top-ranked cluster against
    its best-matching true motif). More intuitive than ARI for presentation:
    "the model's #1 discovered pattern IS motif 2, and found 8 of 9 instances."
    """
    labeled = [i for i, ml in enumerate(motif_labels) if ml >= 0]
    true_motifs = sorted(set(motif_labels[i] for i in labeled))
    k = len(true_motifs)
    if k == 0:
        return [], 0, 0

    motif_totals = Counter(motif_labels[i] for i in labeled)
    cluster_sizes = Counter(cluster_labels)
    cluster_motif_overlap = defaultdict(Counter)
    for i in labeled:
        cluster_motif_overlap[cluster_labels[i]][motif_labels[i]] += 1

    ranked_clusters = sorted(cluster_sizes.keys(), key=lambda c: -cluster_sizes[c])

    rows = []
    claimed_motifs = set()
    for rank, c in enumerate(ranked_clusters[:k], start=1):
        overlap = cluster_motif_overlap.get(c, {})
        if overlap:
            best_motif, best_count = max(overlap.items(), key=lambda kv: kv[1])
            total_labeled_in_cluster = sum(overlap.values())
            precision = best_count / total_labeled_in_cluster
            recall = best_count / motif_totals[best_motif]
            newly_matched = best_motif not in claimed_motifs
            claimed_motifs.add(best_motif)
        else:
            best_motif, precision, recall, newly_matched = None, float("nan"), float("nan"), False
        rows.append({"rank": rank, "cluster": c, "size": cluster_sizes[c],
                      "matched_motif": best_motif, "precision": precision,
                      "recall": recall, "new_motif": newly_matched})
    return rows, len(claimed_motifs), k


def embedding_retrieval_metrics(true_labels, sim_matrix, ks=(1, 3, 5)):
    """Threshold-free, clustering-free retrieval eval (matches the evaluation
    style in Wu, Dannenberg & Xia 2023, "Motif-centric representation
    learning for symbolic music", arXiv:2309.10597): for each labeled window,
    rank every OTHER window (labeled or not, matching their "every other
    sample" pool) by embedding similarity descending, then compute mean
    precision@K / recall@K across all such anchors, plus the AUC of the
    resulting precision-recall curve swept over K=1..N-1.

    Unlike pairwise/macro/ARI (all of which score `cluster_windows`'s output,
    so they inherit whatever distortion `auto_threshold`'s single cutoff
    introduces -- confirmed a real problem this session: Smith-Waterman's
    58-fragments-vs-1-mega-blob swing was a threshold artifact, not
    necessarily a sign the embeddings themselves were bad), this scores the
    embedding space's ranking quality directly, at every threshold at once,
    with no clustering step at all.

    Also computes standard IR summary metrics -- mAP and MRR -- on the same
    ranked lists, as an ARI REPLACEMENT (not an addition to P@k/AUC-PR):
    ARI needs a hard clustering, so it inherits auto_threshold's cutoff
    artifact the same way pairwise/macro do; mAP and MRR need no threshold
    at all, same as P@k/AUC-PR above, but summarize ranking quality with the
    single numbers a reader expects from a retrieval evaluation instead of
    reading off a P@k/R@k curve by eye.
      mAP  = mean over anchors of Average Precision (precision@k averaged
             over only the ranks where a true occurrence appears) -- rewards
             getting ALL of a motif's occurrences near the top, not just the
             first one.
      MRR  = mean over anchors of 1/rank of the FIRST true occurrence --
             answers "how far down the list until the model finds even one
             correct occurrence", the complementary question to mAP.

    sim_matrix: the SAME cosine-similarity-on-centered-embeddings matrix
    already computed for auto_threshold/cluster_windows elsewhere in this
    file -- kept for consistency with every other metric here, not because
    cosine-vs-Euclidean was empirically compared against Wu et al.'s raw
    Euclidean distance choice.

    Returns None if fewer than 2 windows have a true label, or if no labeled
    window has another true occurrence to retrieve. Otherwise a dict with
    precision_at_k/recall_at_k (arrays, index 0 = K=1) covering every K from
    1 up to N-1, auc_pr (float), map/mrr (floats), the requested `ks`
    spot-checks, and per_item_precision_at_k / per_item_ap / per_item_rr:
    per-anchor values (None for windows excluded from scoring -- unlabeled,
    or no other true occurrence exists) -- for coloring a pattern map by
    per-window retrieval quality rather than a single dataset-wide summary
    number.
    """
    n = len(true_labels)
    labeled = [i for i in range(n) if true_labels[i] is not None]
    if len(labeled) < 2:
        return None
    max_k = n - 1
    precisions_at_k = np.zeros(max_k)
    recalls_at_k = np.zeros(max_k)
    per_item_precision_at_k = {k: [None] * n for k in ks if k <= max_k}
    per_item_ap = [None] * n
    per_item_rr = [None] * n
    n_anchors = 0
    ap_sum = 0.0
    rr_sum = 0.0
    for i in labeled:
        candidates = sorted((j for j in range(n) if j != i), key=lambda j: -sim_matrix[i, j])
        total_relevant = sum(1 for j in candidates if true_labels[j] == true_labels[i])
        if total_relevant == 0:
            continue  # no other true occurrence of this window's motif exists
        n_anchors += 1
        n_relevant_so_far = 0
        ap_i = 0.0
        rr_i = 0.0
        for k in range(max_k):
            is_relevant = true_labels[candidates[k]] == true_labels[i]
            if is_relevant:
                n_relevant_so_far += 1
            p_at_k = n_relevant_so_far / (k + 1)
            precisions_at_k[k] += p_at_k
            recalls_at_k[k] += n_relevant_so_far / total_relevant
            if (k + 1) in per_item_precision_at_k:
                per_item_precision_at_k[k + 1][i] = p_at_k
            if is_relevant:
                ap_i += p_at_k                      # AP: sum P@k only at relevant ranks
                if rr_i == 0.0:
                    rr_i = 1.0 / (k + 1)             # MRR: reciprocal rank of FIRST hit
        ap_i /= total_relevant
        per_item_ap[i] = ap_i
        per_item_rr[i] = rr_i
        ap_sum += ap_i
        rr_sum += rr_i
    if n_anchors == 0:
        return None
    mean_precision = precisions_at_k / n_anchors
    mean_recall = recalls_at_k / n_anchors
    order = np.argsort(mean_recall)
    auc_pr = float(np.trapz(mean_precision[order], mean_recall[order]))
    spot = {k: (float(mean_precision[k - 1]), float(mean_recall[k - 1]))
            for k in ks if k <= max_k}
    return {"precision_at_k": mean_precision, "recall_at_k": mean_recall,
            "auc_pr": auc_pr, "map": ap_sum / n_anchors, "mrr": rr_sum / n_anchors,
            "spot": spot, "n_anchors": n_anchors,
            "per_item_precision_at_k": per_item_precision_at_k,
            "per_item_ap": per_item_ap, "per_item_rr": per_item_rr}


def print_retrieval_metrics(true_labels, sim_matrix, tag, ks=(1, 3, 5)):
    """Compute embedding_retrieval_metrics and print one summary line, same
    convention as score()'s ARI/Pairwise/Macro line. Safe no-op (prints
    nothing, returns None) when there's too little labeled data to score."""
    result = embedding_retrieval_metrics(true_labels, sim_matrix, ks=ks)
    if result is None:
        return None
    spot_str = "  ".join(f"P@{k}={p:.3f} R@{k}={r:.3f}" for k, (p, r) in sorted(result["spot"].items()))
    print(f"  [{tag}, retrieval] mAP={result['map']:.4f}  MRR={result['mrr']:.4f}  "
          f"AUC-PR={result['auc_pr']:.4f}  {spot_str}  (n_anchors={result['n_anchors']})")
    return result


def threshold_sweep(sim_matrix, true_labels, tag, n_steps=15, linkage_method="average"):
    """Diagnostic (not a scoring method to pick a winner from): recompute
    ARI/Pairwise-F1 at `n_steps` evenly-spaced thresholds spanning this
    piece's own off-diagonal similarity range, plus mark where auto_threshold
    (Otsu) itself landed. A single auto_threshold ARI/F1 number can't tell
    you whether that score is ROBUST (holds across a wide band of nearby
    thresholds -- real structure) or LUCKY (falls apart a couple percent
    either side -- an artifact of exactly where Otsu happened to cut).

    Prints one line per threshold; does not return the "best" one -- that's
    what silhouette_threshold is for. This is purely for inspecting
    sensitivity, e.g. when comparing two checkpoints whose auto_threshold
    ARI differs by a lot and you want to know if that's a stable difference
    or a coincidence of where each one's histogram happened to get cut.
    """
    n = sim_matrix.shape[0]
    iu = np.triu_indices(n, k=1)
    values = sim_matrix[iu]
    if len(values) < 4:
        print(f"  [{tag}, threshold-sweep] too few pairs to sweep")
        return None
    lo, hi = float(values.min()), float(values.max())
    otsu_t = auto_threshold(sim_matrix)
    labeled_idx = [i for i, l in enumerate(true_labels) if l is not None]
    if len(labeled_idx) < 2:
        print(f"  [{tag}, threshold-sweep] too few labeled windows to score")
        return None
    true_sub = [true_labels[i] for i in labeled_idx]

    print(f"  [{tag}, threshold-sweep] Otsu picked t={otsu_t:.4f} (range {lo:.4f}..{hi:.4f})")
    rows = []
    for t in np.linspace(lo, hi, n_steps):
        labels_all = cluster_windows(sim_matrix, float(t), linkage_method=linkage_method)
        n_clusters = len(set(labels_all))
        pred_sub = [labels_all[i] for i in labeled_idx]
        ari = adjusted_rand_score(true_sub, pred_sub)
        pw = pairwise_classification_metrics(true_sub, pred_sub)
        marker = " <- closest to Otsu's pick" if abs(t - otsu_t) < (hi - lo) / n_steps else ""
        print(f"      t={t:.4f}  n_clusters={n_clusters:3d}  ARI={ari:+.4f}  "
              f"Pairwise F1={pw['f1']:.4f}{marker}")
        rows.append({"t": float(t), "n_clusters": n_clusters, "ari": ari, "pairwise_f1": pw["f1"]})
    return rows


def compare_clustering_methods(true_labels, sim_matrix, tag, show_per_motif=False):
    """Runs the SAME embeddings/similarity matrix through three different
    ways of turning similarity into discrete clusters, side by side:
      - Otsu (auto_threshold): current default everywhere in this pipeline.
      - Silhouette (silhouette_threshold): same hierarchical clustering, but
        picks its threshold by directly scoring cluster separation instead
        of just the 1D similarity-value histogram -- built specifically to
        avoid Otsu's documented failure mode (collapsing a piece with
        several real motifs down into 2 coarse clusters).
      - Affinity propagation: a different clustering algorithm entirely,
        no threshold OR fixed cluster count at all -- cluster count emerges
        from the data.
    No model re-inference needed -- this only re-clusters an already-computed
    similarity matrix three different ways, so it's cheap to call anywhere
    score() already gets called.
    """
    labeled_idx = [i for i, l in enumerate(true_labels) if l is not None]
    if len(labeled_idx) < 2:
        print(f"  [{tag}, cluster-method comparison] too few labeled windows")
        return None
    true_sub = [true_labels[i] for i in labeled_idx]

    results = {}
    otsu_t = auto_threshold(sim_matrix)
    results["otsu"] = cluster_windows(sim_matrix, otsu_t)
    results["silhouette"] = cluster_windows(sim_matrix, silhouette_threshold(sim_matrix))
    results["affinity_propagation"] = affinity_propagation_cluster(sim_matrix)

    print(f"  [{tag}, cluster-method comparison]")
    for name, labels_all in results.items():
        pred_sub = [labels_all[i] for i in labeled_idx]
        ari = adjusted_rand_score(true_sub, pred_sub)
        pw = pairwise_classification_metrics(true_sub, pred_sub)
        macro_rows, macro = macro_cluster_classification_metrics(true_sub, pred_sub)
        n_clusters = len(set(labels_all))
        # size distribution -- checks whether a high n_clusters count is many
        # genuinely distinct groups, or mostly singleton/near-singleton
        # clusters (e.g. adjacent near-duplicate windows within one true
        # occurrence each peeling off as their own "cluster") -- the latter
        # would mean n_clusters alone is a misleading number, an artifact of
        # the clustering objective (silhouette rewards tight small clusters)
        # rather than real musical distinctions.
        sizes = sorted(Counter(labels_all).values(), reverse=True)
        n_singletons = sum(1 for s in sizes if s == 1)
        n_size_le3 = sum(1 for s in sizes if s <= 3)
        print(f"      {name:>20s}: n_clusters={n_clusters:3d}  ARI={ari:+.4f}  "
              f"Pairwise F1={pw['f1']:.4f}  Macro F1={macro['f1']:.4f}")
        print(f"          {'':>20s}  cluster sizes (largest first): {sizes[:10]}"
              f"{'...' if len(sizes) > 10 else ''}  "
              f"({n_singletons} singletons, {n_size_le3} of size<=3)")
        if show_per_motif:
            for r in macro_rows:
                print(f"          motif {r['motif']} -> cluster {r['matched_cluster']}: "
                      f"precision={r['precision']:.2f} recall={r['recall']:.2f} F1={r['f1']:.2f}")
    return results


def macro_cluster_classification_metrics(motif_labels, cluster_labels):
    """Precision/recall/F1 of the clustering assignment, computed per
    GROUND-TRUTH cluster and macro-averaged -- an alternative to both
    pairwise_classification_metrics (which scores same/different agreement
    over every window PAIR, so within-cluster pairs grow quadratically with
    cluster size while cross-cluster pairs only grow linearly, biasing the
    result toward however big a cluster happens to be) and retrieval_metrics
    (which ranks PREDICTED clusters by size and asks what true motif each one
    best matches, so a true motif whose windows got split across several
    small predicted clusters -- none big enough for the top-K cut -- is
    silently never scored at all).

    Here the iteration runs the other way: for EVERY true motif, find its own
    best-overlapping predicted cluster, score precision/recall against that
    one pairing, and average across all true motifs. Every true motif gets
    exactly one row, and the result is comparable to ARI as a single
    chance-corrected-ish summary number but decomposed into precision/recall.
    """
    labeled = [i for i, ml in enumerate(motif_labels) if ml >= 0]
    true_motifs = sorted(set(motif_labels[i] for i in labeled))
    if not true_motifs:
        return [], {"precision": float("nan"), "recall": float("nan"), "f1": float("nan")}

    motif_totals = Counter(motif_labels[i] for i in labeled)
    motif_cluster_overlap = defaultdict(Counter)
    cluster_labeled_totals = Counter(cluster_labels[i] for i in labeled)
    for i in labeled:
        motif_cluster_overlap[motif_labels[i]][cluster_labels[i]] += 1

    rows = []
    for m in true_motifs:
        best_cluster, best_count = motif_cluster_overlap[m].most_common(1)[0]
        precision = best_count / cluster_labeled_totals[best_cluster]
        recall = best_count / motif_totals[m]
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) > 0 else float("nan"))
        rows.append({"motif": m, "matched_cluster": best_cluster,
                      "precision": precision, "recall": recall, "f1": f1})

    macro = {
        "precision": sum(r["precision"] for r in rows) / len(rows),
        "recall": sum(r["recall"] for r in rows) / len(rows),
        "f1": sum(r["f1"] for r in rows) / len(rows),
    }
    return rows, macro


def bootstrap_similarity_se(sim, part_motifs, n_boot=1000, seed=0):
    """Window-level bootstrap SE for the intra-motif mean, inter-motif mean, and
    their Gap, instead of the naive pooled-pair SE (std/sqrt(n_pairs)). The naive
    version treats every pairwise similarity as an independent sample, but they
    aren't -- with W windows there are only W independent embeddings, and each
    one appears in W-1 pairs, so the n_pairs used by the naive formula (up to
    W*(W-1)/2) massively overstates the actual independent sample size and
    understates the true uncertainty. This resamples WINDOWS (not pairs) with
    replacement, recomputes the intra/inter means each time from only the pairs
    among the resampled set, and reports the std of each resulting distribution
    across resamples -- the standard cluster/network bootstrap for this kind of
    pairwise-comparison data.

    Returns (se_intra, se_inter, se_gap).

    Vectorized for the common case of <=1 motif label per window -- one part,
    AND that part's label set has at most one member (no overlapping-motif
    windows). Falls back to the slower exact per-part loop otherwise, which
    also covers real part-splitting. len(pm) <= 1 alone is NOT sufficient here:
    a monophonic (single-part) window can still carry a label SET with more
    than one member when its motifs overlap (see load_annotations), and the
    fast path's plain == comparison would silently give wrong (equality, not
    intersection) semantics for those. The plain Python nested loop was
    O(n_boot * n^2) in pure Python, which is the actual bottleneck on
    beat-level windows (n~100+) -- this vectorizes the O(n^2) inner part with
    numpy per bootstrap draw instead.
    """
    n = len(part_motifs)
    single_label = all(len(pm) <= 1 and all(len(labels) <= 1 for labels in pm.values())
                        for pm in part_motifs)
    rng = np.random.RandomState(seed)

    intra_means, inter_means, gaps = [], [], []

    if single_label:
        def _scalar_label(pm):
            for label_set in pm.values():
                return next(iter(label_set), -1)  # guaranteed exactly one member here
            return -1
        labels = np.array([_scalar_label(pm) for pm in part_motifs])
        for _ in range(n_boot):
            idx = rng.randint(0, n, size=n)
            has_label = labels[idx] >= 0
            sub_sim = sim[np.ix_(idx, idx)]
            sub_labels = labels[idx]
            same_orig = idx[:, None] == idx[None, :]
            same_label = sub_labels[:, None] == sub_labels[None, :]
            both_labeled = has_label[:, None] & has_label[None, :]
            iu = np.triu_indices(n, k=1)
            valid = both_labeled[iu] & ~same_orig[iu]
            intra_mask = valid & same_label[iu]
            inter_mask = valid & ~same_label[iu]
            intra = sub_sim[iu][intra_mask]
            inter = sub_sim[iu][inter_mask]
            if intra.size and inter.size:
                intra_means.append(intra.mean())
                inter_means.append(inter.mean())
                gaps.append(intra.mean() - inter.mean())
    else:
        for _ in range(n_boot):
            idx = rng.randint(0, n, size=n)
            intra, inter = [], []
            for a in range(n):
                for b in range(a + 1, n):
                    i, j = idx[a], idx[b]
                    if i == j:
                        continue
                    for li in part_motifs[i].values():
                        for lj in part_motifs[j].values():
                            if li & lj:
                                intra.append(sim[i, j])
                            else:
                                inter.append(sim[i, j])
            if intra and inter:
                intra_means.append(np.mean(intra))
                inter_means.append(np.mean(inter))
                gaps.append(np.mean(intra) - np.mean(inter))

    se_intra = np.std(intra_means) if intra_means else float("nan")
    se_inter = np.std(inter_means) if inter_means else float("nan")
    se_gap = np.std(gaps) if gaps else float("nan")
    return se_intra, se_inter, se_gap


def bootstrap_gap_se(sim, part_motifs, n_boot=1000, seed=0):
    """Backwards-compatible wrapper returning just the Gap SE -- see
    bootstrap_similarity_se for the full intra/inter/gap breakdown."""
    return bootstrap_similarity_se(sim, part_motifs, n_boot=n_boot, seed=seed)[2]


def evaluate_with_null(embeddings, part_motifs, center=True):
    """Same intra/inter pairing as evaluate(), PLUS a third bucket evaluate()
    silently drops: "null" pairs, where one window has a dominant motif and
    the other has none at all (empty part_motifs dict -- below min_fraction
    for every part). evaluate()'s loop only ever iterates
    part_motifs[i].values(), so a window with an empty dict contributes
    NOTHING to either intra or inter -- motif-vs-genuine-background never
    gets measured at all, even though it's arguably the more practically
    important comparison (most of any real piece is non-motif material, and
    a discovery algorithm's real job is largely distinguishing motif
    material FROM that background, not just from other motifs).

    Returns (sim, intra_sims, inter_sims, null_sims) -- a strict superset of
    evaluate()'s return shape (first three values identical), so existing
    callers of evaluate() are unaffected; this is a separate function, not
    a modification of it."""
    if center:
        mean = embeddings.mean(axis=0)
        embeddings = embeddings - mean
    sim = cosine_sim_matrix(embeddings)
    intra_sims, inter_sims, null_sims = [], [], []
    n = len(embeddings)
    for i in range(n):
        for j in range(i + 1, n):
            has_i, has_j = bool(part_motifs[i]), bool(part_motifs[j])
            if not has_i and not has_j:
                continue
            if has_i and has_j:
                for labels_i in part_motifs[i].values():
                    for labels_j in part_motifs[j].values():
                        if labels_i & labels_j:
                            intra_sims.append(sim[i, j])
                        else:
                            inter_sims.append(sim[i, j])
            else:
                null_sims.append(sim[i, j])
    return sim, intra_sims, inter_sims, null_sims


def evaluate(embeddings, part_motifs, window_bars, center=True):
    """Compute intra/inter motif similarity gaps, pooled across parts/voices.

    center=True subtracts this piece's own mean embedding before computing cosine
    similarity. Raw cosine similarity across a piece's own windows is inflated by
    a shared direction common to nearly all windows (same phenomenon documented in
    centering_gap_analysis.py / shared_direction_diagnostic.png for our main
    dataset collection) -- without centering, both intra- and inter-motif pairs
    read as uniformly high (~0.9+), collapsing the gap this script is trying to
    measure. Centering is the whole point of comparing against this ground truth,
    not an optional extra.

    part_motifs: list of {part_id: set(motif_label, ...)} dicts, one per window
    (see dominant_motifs_per_part). Each window still has exactly ONE embedding
    (the model sees the whole polyphonic window at once) -- but a window can
    carry several ground-truth labels, one SET per voice (a note can belong to
    more than one motif -- elided/overlapping annotations are real, see
    load_annotations), so its embedding gets reused once per (part, label) pair
    when pooling. For monophonic pieces every dict has exactly one part entry,
    so this reduces to the original one-part-per-window behavior; the label SET
    can still have more than one member if the piece has overlapping motifs.
    Two (part, label-set) entries match -- and count as intra-motif -- if their
    sets INTERSECT, not only on exact equality, so a boundary window correctly
    matches windows from either motif it elides. Comparisons are NOT restricted
    to matching parts -- a motif recurring in a different instrument later still
    counts as intra-motif, since the label itself (not which voice played it)
    is what defines "same motif."
    """
    if center:
        mean = embeddings.mean(axis=0)
        embeddings = embeddings - mean
    sim = cosine_sim_matrix(embeddings)
    intra_sims, inter_sims = [], []
    n = len(embeddings)
    for i in range(n):
        for j in range(i + 1, n):
            for labels_i in part_motifs[i].values():
                for labels_j in part_motifs[j].values():
                    if labels_i & labels_j:
                        intra_sims.append(sim[i, j])
                    else:
                        inter_sims.append(sim[i, j])
    return sim, intra_sims, inter_sims


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_report(piece_name, label, window_bars, motif_labels, cluster_labels,
                 intra_sims, inter_sims, sim=None, part_motifs=None):
    print(f"\n{'='*60}")
    print(f"  {piece_name}  [{label}]")
    print(f"{'='*60}")

    # Window-level bootstrap SE for all three (not std/sqrt(n_pairs)) -- pairwise
    # similarities aren't independent samples (each of the W windows appears in
    # W-1 pairs), so pooling all pairs as "n" badly overstates precision. See
    # bootstrap_similarity_se's docstring.
    se_intra = se_inter = se_gap = None
    if intra_sims and inter_sims and sim is not None and part_motifs is not None:
        se_intra, se_inter, se_gap = bootstrap_similarity_se(sim, part_motifs)

    if intra_sims:
        tag = f" ± {se_intra:.4f} [bootstrap]" if se_intra is not None else f" ± {np.std(intra_sims):.4f}"
        print(f"  Intra-motif sim:  {np.mean(intra_sims):.4f}{tag}  (n={len(intra_sims)})")
    else:
        print("  Intra-motif sim:  (no annotated pairs)")
    if inter_sims:
        tag = f" ± {se_inter:.4f} [bootstrap]" if se_inter is not None else f" ± {np.std(inter_sims):.4f}"
        print(f"  Inter-motif sim:  {np.mean(inter_sims):.4f}{tag}  (n={len(inter_sims)})")
    else:
        print("  Inter-motif sim:  (no annotated pairs)")
    if intra_sims and inter_sims:
        gap = np.mean(intra_sims) - np.mean(inter_sims)
        if se_gap is not None:
            print(f"  Gap (intra-inter):{gap:+.4f} ± {se_gap:.4f}  ({gap/se_gap:.1f} SE from 0)  "
                  f"[window-level bootstrap]")
        else:
            se_intra_naive = np.std(intra_sims) / np.sqrt(len(intra_sims))
            se_inter_naive = np.std(inter_sims) / np.sqrt(len(inter_sims))
            se_gap = np.sqrt(se_intra_naive**2 + se_inter_naive**2)
            print(f"  Gap (intra-inter):{gap:+.4f} ± {se_gap:.4f}  ({gap/se_gap:.1f} SE from 0)  "
                  f"[naive pooled-pair SE -- overstates precision, see bootstrap_similarity_se]")

    # ARI compares predicted clusters to true motifs directly -- unlike the gap
    # above, this DOES depend on --threshold, since it's scoring the actual
    # clustering the threshold produces (not just the underlying embedding
    # similarities). Restricted to windows with a valid, UNAMBIGUOUS true motif
    # label -- ARI/pairwise/retrieval compare partitions where every item has
    # exactly one true class, so a window with 2+ overlapping motif labels
    # (elision, see load_annotations) has no single correct answer to score
    # against. Rather than silently forcing dominant_motif's majority-vote pick
    # on these (which motif_labels already did for display purposes), they're
    # excluded from these metrics the same way unannotated windows are --
    # Gap/Intra/Inter above already handled them correctly via set intersection
    # and don't need this exclusion.
    is_ambiguous = [any(len(label_set) > 1 for label_set in pm.values()) for pm in part_motifs] \
        if part_motifs is not None else [False] * len(motif_labels)
    n_ambiguous = sum(is_ambiguous)
    if n_ambiguous:
        print(f"  ({n_ambiguous} windows excluded from ARI/pairwise/retrieval as ambiguous -- "
              f"2+ overlapping true motifs, no single correct label)")
    motif_labels_for_ari = [-1 if is_ambiguous[i] else ml for i, ml in enumerate(motif_labels)]

    labeled = [i for i, ml in enumerate(motif_labels_for_ari) if ml >= 0]
    if len(labeled) >= 2:
        ari = adjusted_rand_score([motif_labels_for_ari[i] for i in labeled],
                                   [cluster_labels[i] for i in labeled])
        n_true = len(set(motif_labels_for_ari[i] for i in labeled))
        n_pred = len(set(cluster_labels[i] for i in labeled))
        print(f"  Cluster agreement (ARI vs true motifs): {ari:+.4f}  "
              f"({n_true} true motifs, {n_pred} predicted clusters among labeled windows)")

        pw = pairwise_classification_metrics([motif_labels_for_ari[i] for i in labeled],
                                              [cluster_labels[i] for i in labeled])
        print(f"  Pairwise \"same pattern\" precision={pw['precision']:.4f}  "
              f"recall={pw['recall']:.4f}  F1={pw['f1']:.4f}  "
              f"(tp={pw['tp']} fp={pw['fp']} fn={pw['fn']} tn={pw['tn']})")

        retr_rows, n_discovered, k_true = retrieval_metrics(motif_labels_for_ari, cluster_labels)
        print(f"  Top-{k_true} retrieval (ranked by cluster size): "
              f"{n_discovered}/{k_true} true motifs discovered")
        for r in retr_rows:
            motif_str = f"motif {r['matched_motif']+1}" if r["matched_motif"] is not None else "no match"
            new_str = "" if r["new_motif"] else "  [duplicate match, already claimed]"
            print(f"    #{r['rank']} cluster {r['cluster']} (size={r['size']:3d}): "
                  f"{motif_str:>10}  precision={r['precision']:.2f}  recall={r['recall']:.2f}{new_str}")

    print()
    print(f"  {'Measure':>8}  {'True motif':>10}  {'Cluster':>8}")
    print(f"  {'-'*8}  {'-'*10}  {'-'*8}")
    for bar, ml, cl in zip(window_bars, motif_labels, cluster_labels):
        ml_str = f"motif {ml+1}" if ml >= 0 else "none"
        print(f"  {bar:>8}  {ml_str:>10}  {cl:>8}")


def plot_heatmap(sim_matrix, window_bars, motif_labels, title, output_path):
    n = len(window_bars)
    fig, ax = plt.subplots(figsize=(max(6, n * 0.3), max(5, n * 0.3)))

    # -1..1 (RdYlGn) matches this project's convention elsewhere for centered
    # similarity -- the old 0.7..1.0 viridis scale assumed raw (always-high) values.
    im = ax.imshow(sim_matrix, vmin=-1.0, vmax=1.0, cmap="RdYlGn", aspect="auto")
    plt.colorbar(im, ax=ax)

    motif_colors = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00"]
    tick_labels = []
    for bar, ml in zip(window_bars, motif_labels):
        if ml >= 0:
            tick_labels.append(f"bar{bar}(m{ml})")
        else:
            tick_labels.append(f"bar{bar}")

    ax.set_xticks(range(n))
    ax.set_xticklabels(tick_labels, rotation=90, fontsize=7)
    ax.set_yticks(range(n))
    ax.set_yticklabels(tick_labels, fontsize=7)
    ax.set_title(title, fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close()
    print(f"  Saved heatmap → {output_path}")


CLUSTER_COLORS = [
    "#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00",
    "#a65628", "#f781bf", "#999999", "#66c2a5", "#fc8d62",
    "#8da0cb", "#e78ac3", "#a6d854", "#ffd92f", "#e5c494",
]


def distinct_colors(n):
    """n distinct colors with no collisions for any realistic cluster count (unlike
    indexing CLUSTER_COLORS with %, which silently wraps and gives two different
    clusters/motifs the SAME color once n exceeds len(CLUSTER_COLORS) -- this is
    exactly what made cluster 2 and cluster 17 look identical in one pattern map,
    which we initially misread as "the model merged these into one group" when it
    had actually correctly kept them separate)."""
    if n <= len(CLUSTER_COLORS):
        return CLUSTER_COLORS[:n]
    import matplotlib.pyplot as _plt
    qualitative = list(_plt.cm.tab20.colors) + list(_plt.cm.tab20b.colors) + list(_plt.cm.tab20c.colors)
    if n <= len(qualitative):
        return qualitative[:n]
    cmap = _plt.cm.get_cmap("hsv", n)
    return [cmap(i) for i in range(n)]


def true_motif_runs(piece_dict, note_to_motif):
    """Ground-truth motif segments derived directly from note-level annotation
    label transitions, NOT from any window grid. motif_label_set() fractionally
    votes a label over an arbitrarily-positioned window, so its boundaries
    drift away from the real motif boundaries whenever the window grid doesn't
    happen to line up with them (e.g. a pickup measure offsetting every
    window by the pickup's duration) -- this instead walks the piece's own
    notes in time order and cuts a new segment exactly where the annotated
    label set changes, so segment boundaries always land on the real motif
    boundaries regardless of window size/step/pickup offset.

    Returns list of (start, end, label) tuples where label is a single int
    (min of the note's label set, or -1 if unannotated) for coloring -- the
    run boundary itself still respects the FULL label set, so a genuinely
    multi-label (elided/ensemble-shared) note doesn't get silently merged
    into a neighboring single-label run.
    """
    notes = []
    for m in piece_dict["measures"]:
        m_start = float(m["start"])
        for n in m["notes"]:
            notes.append((m_start + float(n["start"]), n["dur"], n["midi_idx"]))
    notes.sort(key=lambda t: (t[0], t[2]))
    runs = []
    cur_key = None
    cur_start = cur_end = None
    for abs_start, dur, midi_idx in notes:
        label_set = frozenset(note_to_motif.get(midi_idx, []))
        end = abs_start + dur
        if label_set != cur_key:
            if cur_key is not None:
                runs.append((cur_start, cur_end, min(cur_key) if cur_key else -1))
            cur_key = label_set
            cur_start = abs_start
            cur_end = end
        else:
            cur_end = max(cur_end, end)
    if cur_key is not None:
        runs.append((cur_start, cur_end, min(cur_key) if cur_key else -1))
    return runs


def _match_colors(motif_labels, cluster_labels, extra_motif_labels=None):
    """Shared by plot_pattern_map and plot_pattern_timeline: assign each true
    motif a color, then greedily match each motif to its single best-
    overlapping cluster (strongest overlap first, one-to-one) so a cluster
    that clearly corresponds to a real motif reads as the same color at a
    glance -- every other cluster (extra fragments, or ones that don't
    cleanly match any motif) keeps its own distinct color instead of
    collapsing into the motif palette. extra_motif_labels (optional) widens
    the color palette to also cover motifs that appear in true_motif_runs but
    were never a window's dominant label (so were about to be missing from
    the palette) -- it does NOT participate in cluster voting. Returns
    (motif_colors, cluster_colors, cluster_to_matched_motif)."""
    uniq_motifs = sorted(set(m for m in motif_labels if m is not None) - {-1}
                          | (set(extra_motif_labels or []) - {-1}))
    uniq_clusters = sorted(set(c for c in cluster_labels if c is not None))
    motif_palette = distinct_colors(len(uniq_motifs))
    if len(motif_palette) >= 2:
        motif_palette[0], motif_palette[1] = motif_palette[1], motif_palette[0]
    motif_colors = dict(zip(uniq_motifs, motif_palette))
    motif_colors[-1] = "#dddddd"

    from collections import Counter
    cluster_to_motif_votes = {c: Counter() for c in uniq_clusters}
    for ml, cl in zip(motif_labels, cluster_labels):
        if ml is not None and cl is not None and ml >= 0:
            cluster_to_motif_votes[cl][ml] += 1

    candidates = sorted(
        ((cnt, motif, c) for c, votes in cluster_to_motif_votes.items() for motif, cnt in votes.items()),
        key=lambda t: -t[0]
    )
    claimed_motifs, claimed_clusters = set(), set()
    matched_cluster_color = {}
    cluster_to_matched_motif = {}
    for cnt, motif, c in candidates:
        if motif in claimed_motifs or c in claimed_clusters:
            continue
        matched_cluster_color[c] = motif_colors[motif]
        cluster_to_matched_motif[c] = motif
        claimed_motifs.add(motif)
        claimed_clusters.add(c)

    unmatched_clusters = [c for c in uniq_clusters if c not in matched_cluster_color]
    fallback_pool = [col for col in distinct_colors(len(unmatched_clusters) + len(uniq_motifs))
                     if col not in motif_colors.values()]
    fallback_iter = iter(fallback_pool)
    cluster_colors = dict(matched_cluster_color)
    for c in unmatched_clusters:
        cluster_colors[c] = next(fallback_iter, "#999999")
    return motif_colors, cluster_colors, cluster_to_matched_motif


def _pack_rows(spans):
    """Greedy interval-graph row assignment: spans (start, end) that overlap
    in time get different rows; non-overlapping spans reuse a row. Standard
    greedy works here because ties are processed in start order and each
    span goes in the first row whose last-placed span already ended."""
    order = sorted(range(len(spans)), key=lambda i: spans[i][0])
    row_ends = []  # row_ends[r] = end time of the last span placed in row r
    row_of = [0] * len(spans)
    for i in order:
        start, end = spans[i]
        placed = False
        for r, re_ in enumerate(row_ends):
            if re_ <= start:
                row_ends[r] = end
                row_of[i] = r
                placed = True
                break
        if not placed:
            row_of[i] = len(row_ends)
            row_ends.append(end)
    return row_of, max(1, len(row_ends))


def majority_vote_cluster_runs(window_spans, cluster_labels):
    """Collapse overlapping sliding-window cluster assignments into a single
    continuous row of merged runs, instead of stacking overlapping windows
    into separate rows (_pack_rows) -- the stacked-row approach leaves
    periodic gaps WITHIN a row whenever step < window width, since windows
    two apart (sharing a row) aren't adjacent to each other even though the
    full overlapping sequence has no real gap (verified: 1.5-beat/1-beat-step
    Bach windows pack into 2 rows with a real 0.5-beat empty space between
    consecutive same-row windows).

    At each moment in time, takes whichever cluster the PLURALITY of windows
    covering that moment agree on. A tie (no unique plurality winner) is kept
    as label=None ("ambiguous") rather than silently picking a winner --
    a tie means the model's own clustering was genuinely unstable across the
    overlapping windows at that point, which is itself a real signal.

    Returns list of (start, end, label) merged runs, adjacent equal-label
    runs combined into one.
    """
    boundaries = sorted(set(t for s, e in window_spans for t in (s, e)))
    raw = []
    for a, b in zip(boundaries, boundaries[1:]):
        if b <= a:
            continue
        mid = (a + b) / 2
        covering = [cl for (s, e), cl in zip(window_spans, cluster_labels) if s <= mid < e]
        if not covering:
            continue
        counts = Counter(covering)
        max_count = max(counts.values())
        winners = [lbl for lbl, c in counts.items() if c == max_count]
        label = winners[0] if len(winners) == 1 else None
        raw.append((a, b, label))

    runs = []
    for s, e, l in raw:
        if runs and runs[-1][2] == l and abs(runs[-1][1] - s) < 1e-9:
            runs[-1] = (runs[-1][0], e, l)
        else:
            runs.append((s, e, l))
    return runs


def plot_pattern_timeline(window_spans, motif_labels, cluster_labels, piece_dict, piece_name, window_tag, label,
                           output_path, true_runs=None):
    """Continuous-time replacement for plot_pattern_map, for the two cases
    where a fixed-width adjacent-cell strip stops making sense: sliding
    windows (which genuinely overlap in time -- squeezing them into tidy
    adjacent cells hides that and makes the strip look "misaligned" against
    the real motif boundaries) and polyphonic per-stream maps (see
    urpattern_eval_polyphonic.py). Each window is drawn as a rectangle
    spanning its REAL [start, end) beat range on a continuous beat axis;
    overlapping windows stack into extra sub-rows (_pack_rows) instead of
    being forced into fake adjacency. Measure gridlines with their real
    measure numbers are drawn directly on the same axis, since it's already
    a true time axis -- no separate per-tick "M(n)" annotation needed.

    window_spans: list of (start_beat, end_beat), same order/length as
    motif_labels/cluster_labels.

    true_runs (optional): output of true_motif_runs(piece_dict, note_to_motif)
    -- list of (start, end, label) segments cut at the REAL annotation
    boundaries instead of the window grid. When given, the top ("true motif")
    row is drawn from these segments instead of window_spans/motif_labels, so
    it shows the actual motif structure even when the window grid (pickup
    offset, window size not evenly dividing the motif length, etc.) doesn't
    line up with it. Color assignment/legend still comes from the window-
    level motif_labels/cluster_labels voting (_match_colors) -- true_runs
    only changes where the rectangles are drawn, not which cluster gets
    matched to which motif color.
    """
    extra_labels = [l for _, _, l in true_runs] if true_runs else None
    motif_colors, cluster_colors, cluster_to_matched_motif = _match_colors(
        motif_labels, cluster_labels, extra_motif_labels=extra_labels)
    cluster_colors[None] = "#bbbbbb"  # tie/ambiguous -- see majority_vote_cluster_runs

    motif_spans = [(s, e) for s, e, _ in true_runs] if true_runs else window_spans
    motif_row_labels = [l for _, _, l in true_runs] if true_runs else motif_labels

    # Model-cluster row: collapse overlapping sliding windows into one
    # continuous majority-vote row instead of stacking them into multiple
    # rows (see majority_vote_cluster_runs docstring for why the stacked
    # version has spurious periodic gaps).
    cluster_runs = majority_vote_cluster_runs(window_spans, cluster_labels)
    cluster_spans = [(s, e) for s, e, _ in cluster_runs]
    cluster_row_labels = [l for _, _, l in cluster_runs]

    motif_rows, n_motif_rows = _pack_rows(motif_spans)
    n_cluster_rows = 1
    cluster_rows = [0] * len(cluster_spans)

    t_min = min([s for s, e in window_spans] + [s for s, e in motif_spans])
    t_max = max([e for s, e in window_spans] + [e for s, e in motif_spans])
    fig_width = min(max(10, (t_max - t_min) * 0.35), 24)
    row_h = 0.35
    fig_h = 1.0 + row_h * (n_motif_rows + n_cluster_rows) + 0.6
    fig, axes = plt.subplots(2, 1, figsize=(fig_width, fig_h), sharex=True,
                              gridspec_kw={"height_ratios": [n_motif_rows, n_cluster_rows]})

    for i, (start, end) in enumerate(motif_spans):
        w = end - start
        axes[0].barh(motif_rows[i], w, left=start, height=0.85, color=motif_colors[motif_row_labels[i]],
                     edgecolor="white", linewidth=0.4, align="edge")
    for i, (start, end) in enumerate(cluster_spans):
        w = end - start
        axes[1].barh(cluster_rows[i], w, left=start, height=0.85, color=cluster_colors[cluster_row_labels[i]],
                     edgecolor="white", linewidth=0.4, align="edge")

    for ax, n_rows, ylabel in ((axes[0], n_motif_rows, "true motif"), (axes[1], n_cluster_rows, "model cluster")):
        ax.set_ylim(-0.15, n_rows - 0.15)
        ax.invert_yaxis()
        ax.set_yticks([])
        ax.set_ylabel(ylabel, fontsize=9, rotation=0, ha="right", va="center")

    # Measure gridlines + numbers directly on the real time axis.
    measure_starts = [float(m["start"]) for m in piece_dict["measures"] if t_min - 1 <= m["start"] <= t_max + 1]
    measure_nums = {float(m["start"]): m.get("num", "?") for m in piece_dict["measures"]}
    for ms in measure_starts:
        axes[0].axvline(ms, color="#444444", linewidth=1.0, linestyle="--", alpha=0.9, zorder=3)
        axes[1].axvline(ms, color="#444444", linewidth=1.0, linestyle="--", alpha=0.9, zorder=3)
    axes[1].set_xticks(measure_starts)
    axes[1].set_xticklabels([f"M{measure_nums[ms]}" for ms in measure_starts], rotation=90, fontsize=7)
    axes[1].set_xlim(t_min, t_max)
    axes[1].set_xlabel("measure number (real time axis)")
    axes[0].set_title(f"{piece_name} -- {label} ({window_tag} windows): true motif vs. model cluster",
                       fontweight="bold")

    motif_handles = [mpatches.Patch(color=c, label=f"motif {m+1}" if m >= 0 else "unannotated")
                      for m, c in sorted(motif_colors.items())]
    motif_legend = fig.legend(handles=motif_handles, loc="lower center", bbox_to_anchor=(0.5, -0.05),
                               ncol=min(8, len(motif_handles)), fontsize=7, title="true motif")
    fig.add_artist(motif_legend)
    cluster_handles = [
        mpatches.Patch(color=c,
                        label=(f"cluster {cl} (= motif {cluster_to_matched_motif[cl] + 1})"
                               if cl in cluster_to_matched_motif else f"cluster {cl}")
                        if cl is not None else "ambiguous (tied)")
        for cl, c in sorted(cluster_colors.items(), key=lambda kv: (kv[0] is None, kv[0]))
    ]
    fig.legend(handles=cluster_handles, loc="lower center", bbox_to_anchor=(0.5, -0.18),
               ncol=min(6, len(cluster_handles)), fontsize=7, title="model cluster")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved pattern timeline -> {output_path}")


def plot_cluster_only_timeline(window_spans, cluster_labels, piece_dict, piece_name, window_tag, label,
                                output_path):
    """Single-row pattern map showing only the model's discovered clusters,
    for pieces with NO ground-truth motif annotation (unannotated-dataset
    pattern discovery) -- there's no "true motif" row to compare against,
    so this is the one-row counterpart to plot_pattern_timeline's two-row
    true-vs-model layout. Sliding-window overlaps still collapse to one
    continuous row via majority_vote_cluster_runs, same as the model-cluster
    row there.
    """
    cluster_runs = majority_vote_cluster_runs(window_spans, cluster_labels)
    cluster_spans = [(s, e) for s, e, _ in cluster_runs]
    cluster_row_labels = [l for _, _, l in cluster_runs]

    uniq_clusters = sorted(set(cluster_labels))
    palette = distinct_colors(len(uniq_clusters))
    cluster_colors = dict(zip(uniq_clusters, palette))
    cluster_colors[None] = "#bbbbbb"  # tie/ambiguous, see majority_vote_cluster_runs

    cluster_rows, n_cluster_rows = [0] * len(cluster_spans), 1

    t_min = min(s for s, e in window_spans)
    t_max = max(e for s, e in window_spans)
    fig_width = min(max(10, (t_max - t_min) * 0.35), 24)
    row_h = 0.35
    fig_h = 1.0 + row_h * n_cluster_rows + 0.5
    fig, ax = plt.subplots(1, 1, figsize=(fig_width, fig_h))

    for i, (start, end) in enumerate(cluster_spans):
        w = end - start
        ax.barh(cluster_rows[i], w, left=start, height=0.85, color=cluster_colors[cluster_row_labels[i]],
                edgecolor="white", linewidth=0.4, align="edge")

    ax.set_ylim(-0.15, n_cluster_rows - 0.15)
    ax.invert_yaxis()
    ax.set_yticks([])
    ax.set_ylabel("model cluster", fontsize=9, rotation=0, ha="right", va="center")

    measure_starts = [float(m["start"]) for m in piece_dict["measures"] if t_min - 1 <= m["start"] <= t_max + 1]
    measure_nums = {float(m["start"]): m.get("num", "?") for m in piece_dict["measures"]}
    for ms in measure_starts:
        ax.axvline(ms, color="#444444", linewidth=1.0, linestyle="--", alpha=0.9, zorder=3)
    ax.set_xticks(measure_starts)
    ax.set_xticklabels([f"M{measure_nums[ms]}" for ms in measure_starts], rotation=90, fontsize=7)
    ax.set_xlim(t_min, t_max)
    ax.set_xlabel("measure number (real time axis)")
    ax.set_title(f"{piece_name} -- {label} ({window_tag} windows): discovered clusters (no ground truth)",
                 fontweight="bold")

    handles = [mpatches.Patch(color=c, label=f"cluster {cl}" if cl is not None else "ambiguous (tied)")
               for cl, c in sorted(cluster_colors.items(), key=lambda kv: (kv[0] is None, kv[0]))
               if cl in cluster_row_labels or cl is None and None in cluster_row_labels]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.12),
               ncol=min(8, len(handles)), fontsize=7, title="model cluster")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved cluster-only timeline -> {output_path}")


def plot_pattern_map(window_bars, motif_labels, cluster_labels, piece_name, window_tag, label, output_path,
                      measure_starts=None, full_time_grid=None):
    """
    Same visual idea as pattern_discovery.py's pattern map: a horizontal strip over
    time, colored by group. Here two strips, stacked and aligned on the same measure
    axis, for direct comparison:
      - top:    ground-truth motif label (from URPattern's human annotation)
      - bottom: the model's own cluster assignment at this checkpoint/threshold
    Agreement between the two strips (same color pattern in both) is the model
    correctly recovering real motif structure; disagreement is either a model
    limitation or the clustering threshold being off.

    full_time_grid: complete "tX.X" label sequence including beats that make_beat_windows
    dropped for having <2 notes. Without this, the plotted strip silently compresses
    those gaps away (adjacent cells always look adjacent on screen even if they're not
    adjacent in time) -- passing it backfills the missing slots as a distinct "no
    window" cell so the strip's horizontal extent reflects real elapsed time.
    """
    is_gap = [False] * len(window_bars)
    if full_time_grid is not None:
        existing = {b: (ml, cl) for b, ml, cl in zip(window_bars, motif_labels, cluster_labels)}
        window_bars, motif_labels, cluster_labels, is_gap = [], [], [], []
        for b in full_time_grid:
            if b in existing:
                ml, cl = existing[b]
                window_bars.append(b); motif_labels.append(ml); cluster_labels.append(cl); is_gap.append(False)
            else:
                window_bars.append(b); motif_labels.append(None); cluster_labels.append(None); is_gap.append(True)

    n = len(window_bars)
    x = list(range(n))

    motif_colors, cluster_colors, cluster_to_matched_motif = _match_colors(motif_labels, cluster_labels)
    GAP_COLOR = "#f7f7f5"

    fig_width = min(max(10, n * 0.15), 20)
    fig, axes = plt.subplots(2, 1, figsize=(fig_width, 2.6), sharex=True)
    for i in range(n):
        if is_gap[i]:
            axes[0].barh(0, 1, left=i, height=0.8, color=GAP_COLOR, hatch="//",
                         edgecolor="#cccccc", linewidth=0.5)
            axes[1].barh(0, 1, left=i, height=0.8, color=GAP_COLOR, hatch="//",
                         edgecolor="#cccccc", linewidth=0.5)
            continue
        axes[0].barh(0, 1, left=i, height=0.8, color=motif_colors[motif_labels[i]],
                     edgecolor="white", linewidth=0.5)
        axes[1].barh(0, 1, left=i, height=0.8, color=cluster_colors[cluster_labels[i]],
                     edgecolor="white", linewidth=0.5)

    axes[0].set_yticks([]); axes[0].set_ylabel("true motif", fontsize=9, rotation=0, ha="right", va="center")
    axes[1].set_yticks([]); axes[1].set_ylabel("model cluster", fontsize=9, rotation=0, ha="right", va="center")
    axes[1].set_xticks(x)
    # window_bars means two different things depending on windowing mode:
    # make_windows (bar-based) returns plain measure-number ints; make_beat_windows
    # returns pre-formatted time strings like "t2.5" (beats from the start of the
    # piece, NOT a measure number). Blindly wrapping both as "meas{b}" produced
    # nonsense like "meast2.5" next to an axis mislabeled "measure number" for
    # beat-mode runs -- detect which mode we're in and label accordingly.
    beat_mode = isinstance(window_bars[0], str)
    if beat_mode and measure_starts is not None:
        # Label only the windows that fall on an actual measure downbeat --
        # more musically legible than every beat, and correct even when
        # measure length varies (e.g. Debussy-Syrinx's 3/4 with two 2/4 bars)
        # since it checks each window's real time against real measure starts
        # rather than assuming a fixed step.
        starts = set(round(s, 3) for s in measure_starts)
        labels = [str(b) if round(float(b[1:]), 3) in starts else "" for b in window_bars]
        axes[1].set_xticklabels(labels, rotation=90, fontsize=7)
        axes[1].set_xlabel("time (beats from piece start) -- labeled at measure downbeats")
    elif beat_mode:
        # Fallback: no measure info available -- thin labels by position instead.
        label_step = max(1, n // 40)
        labels = [str(b) if i % label_step == 0 else "" for i, b in enumerate(window_bars)]
        axes[1].set_xticklabels(labels, rotation=90, fontsize=7)
        axes[1].set_xlabel("time (beats from piece start)")
    else:
        label_step = max(1, n // 40)
        labels = [f"meas{b}" if i % label_step == 0 else "" for i, b in enumerate(window_bars)]
        axes[1].set_xticklabels(labels, rotation=90, fontsize=7)
        axes[1].set_xlabel("measure number")
    axes[1].set_xlim(-0.5, n - 0.5)
    axes[0].set_title(f"{piece_name} -- {label} ({window_tag} windows): true motif vs. model cluster",
                       fontweight="bold")

    motif_handles = [mpatches.Patch(color=c, label=f"motif {m+1}" if m >= 0 else "unannotated")
                      for m, c in sorted(motif_colors.items())]
    if any(is_gap):
        motif_handles.append(mpatches.Patch(facecolor=GAP_COLOR, hatch="//", edgecolor="#cccccc",
                                             label="no window (too sparse)"))
    motif_legend = fig.legend(handles=motif_handles, loc="lower center", bbox_to_anchor=(0.5, -0.15),
                               ncol=min(8, len(motif_handles)), fontsize=7, title="true motif")
    fig.add_artist(motif_legend)

    # Second legend for the "model cluster" strip -- previously unlabeled entirely,
    # so an unmatched cluster (extra fragment, or one that doesn't cleanly
    # correspond to any true motif) was just an unidentifiable color with no way
    # to know which cluster it was. Matched clusters note which motif they were
    # matched to (same color, but the label makes the correspondence explicit
    # instead of relying on the reader to visually match colors between the two
    # legends); unmatched clusters get their own cluster-number label.
    cluster_handles = [
        mpatches.Patch(color=c,
                        label=f"cluster {cl} (= motif {cluster_to_matched_motif[cl] + 1})"
                        if cl in cluster_to_matched_motif else f"cluster {cl}")
        for cl, c in sorted(cluster_colors.items())
    ]
    fig.legend(handles=cluster_handles, loc="lower center", bbox_to_anchor=(0.5, -0.28),
               ncol=min(6, len(cluster_handles)), fontsize=7, title="model cluster")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved pattern map -> {output_path}")

def plot_comparison(sim_matrices, all_cluster_labels, labels, window_bars, motif_labels, title, output_path):
    n_models = len(sim_matrices)
    n = len(window_bars)
    fig, axes = plt.subplots(1, n_models, figsize=(max(6, n * 0.3) * n_models, max(5, n * 0.3)))
    if n_models == 1:
        axes = [axes]

    tick_labels = [f"m{bar}(motif{ml+1})" if ml >= 0 else f"m{bar}"
                   for bar, ml in zip(window_bars, motif_labels)]

    vmax = 1.0

    for ax, sim, cluster_labels, lbl in zip(axes, sim_matrices, all_cluster_labels, labels):
        im = ax.imshow(sim, vmin=-1.0, vmax=vmax, cmap="RdYlGn", aspect="auto")
        plt.colorbar(im, ax=ax)
        ax.set_xticks(range(n))
        ax.set_xticklabels(tick_labels, rotation=90, fontsize=6)
        ax.set_yticks(range(n))
        yticklabels = ax.set_yticklabels(tick_labels, fontsize=6)
        # color each y-tick label by its cluster
        unique_clusters = sorted(set(cluster_labels))
        color_map = dict(zip(unique_clusters, distinct_colors(len(unique_clusters))))
        for ytl, cl in zip(yticklabels, cluster_labels):
            ytl.set_color(color_map[cl])
        ax.set_title(f"{lbl}  ({len(unique_clusters)} clusters)", fontsize=10)

    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close()
    print(f"  Saved comparison → {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--piece", required=True,
                        help="URPattern piece name, e.g. Bach-CelloSuite1-3Courante")
    parser.add_argument("--checkpoint", nargs="+", required=True,
                        help="One or more checkpoint paths")
    parser.add_argument("--labels", nargs="+",
                        help="Display labels for each checkpoint (default: pretrain, contrastive...)")
    parser.add_argument("--bar_len", type=int, default=4)
    parser.add_argument("--step", type=int, default=None,
                        help="Window step in bars (default: bar_len = non-overlapping)")
    parser.add_argument("--n_notes", type=int, default=None,
                        help="Window by a fixed NOTE COUNT instead of a fixed time span -- "
                             "takes priority over --beat_len/--bar_len if set. See "
                             "make_note_count_windows().")
    parser.add_argument("--n_notes_step", type=int, default=None,
                        help="Window step in notes (default: n_notes = non-overlapping)")
    parser.add_argument("--beat_len", type=_parse_beat_len_arg, default=None,
                        help="Window size in quarter notes (overrides bar_len if set). Pass 'auto' to "
                             "derive it from the piece's own dominant measure duration (true 1-bar) "
                             "instead of hand-picking a value per piece.")
    parser.add_argument("--beat_step", type=_parse_beat_len_arg, default=None,
                        help="Beat-window step in quarter notes (default: beat_len = non-overlapping). "
                             "E.g. beat_len=3.0 step=1.0 slides a 1-bar-long (3/4) window by 1 beat. "
                             "Pass 'auto' for half of the resolved beat_len (true half-bar slide).")
    parser.add_argument("--beat_start_measure", type=int, default=None,
                        help="Start the beat-window sliding grid at this measure's downbeat instead "
                             "of the earliest note's own start time -- use to skip a pickup/anacrusis "
                             "measure (e.g. --beat_start_measure 2) so the first window lands on a "
                             "clean downbeat rather than on the pickup note.")
    parser.add_argument("--cluster-method", choices=["average", "complete", "ward", "affinity"], default="average",
                        help="'average'/'complete'/'ward' are linkage methods for hierarchical "
                             "clustering (see cluster_windows()'s docstring) and still need "
                             "--threshold. 'affinity' uses affinity_propagation_cluster() instead -- "
                             "message-passing directly on the similarity matrix, no --threshold or "
                             "cluster count needed at all (--threshold is ignored if set). 'average' "
                             "is what every run so far has used. 'complete' merges only when the "
                             "FARTHEST pair between two clusters is close, tending toward "
                             "tighter/more numerous clusters. 'ward' minimizes within-cluster "
                             "variance -- technically assumes Euclidean distance, not the "
                             "cosine-derived distance used here, so treat as empirical, not "
                             "theoretically ideal for this data.")
    parser.add_argument("--threshold", type=_parse_threshold_arg, default=0.5,
                        help="Clustering threshold. NOTE: was 0.93, calibrated for raw cosine "
                             "similarity -- centered similarity (now the default) has a much "
                             "wider, more meaningful range, so that threshold no longer applies. "
                             "Pass 'auto' to derive it per checkpoint from that run's own "
                             "similarity distribution (Otsu's method) instead of a fixed value, or "
                             "'silhouette' to instead sweep candidates and pick by resulting "
                             "cluster-separation quality (silhouette score) -- Otsu can pick a cutoff "
                             "that collapses several genuinely distinct motifs into few coarse "
                             "clusters since it only looks at the similarity-VALUE histogram, blind "
                             "to how many clusters that cutoff produces; silhouette scores the "
                             "resulting clustering directly. See silhouette_threshold()'s docstring.")
    parser.add_argument("--no_center", action="store_true",
                        help="use raw cosine similarity instead of mean-centered (not recommended -- "
                             "see evaluate()'s docstring)")
    parser.add_argument("--min_fraction", type=float, default=0.3,
                        help="Min fraction of notes that must be annotated for a window to count")
    parser.add_argument("--use_cached_embeddings", action="store_true",
                        help="reuse a previously-saved {piece}_{window_tag}_{label}_embeddings.npy "
                             "instead of re-running the model -- for cheaply testing a different "
                             "--threshold or --no_center on the same piece/bar_len/checkpoint")
    parser.add_argument("--output_dir", default=_os.path.join(_P.LEGACY_TRANSFORMATIONS, "results/urpattern_eval"))
    parser.add_argument("--whole_piece", action="store_true",
                        help="Encode the whole piece once, then pool each window's embedding "
                             "from that single pass (see get_embeddings_whole_piece) instead of "
                             "encoding every window in isolation with zero surrounding context "
                             "(the default get_embedding path).")
    parser.add_argument("--proj-ckpts", nargs="+", default=None,
                        help="Per-checkpoint projection-head paths (full_finetuned.ckpt), "
                             "aligned with --checkpoint; pass '-' for checkpoints without one. "
                             "Applied to the pooled window embeddings, matching where the head "
                             "sits in training. Labels get a '+proj' suffix (also keeps the "
                             "embedding cache separate from head-less runs).")
    parser.add_argument("--cfgs", nargs="+", default=None,
                        help="Per-checkpoint config.yaml matching that checkpoint's backbone "
                             "architecture, aligned with --checkpoint; pass '-' for checkpoints "
                             "that use the default (graph_edge_pretrain/config.yaml, no dpitch "
                             "field). Required for any dpitch-aware checkpoint (v17/v18 use "
                             "~/runs/graph_edge_pretrain_dpitch_fixed/config.yaml) -- see "
                             "load_model()'s docstring for why.")
    parser.add_argument("--pool-ckpts", nargs="+", default=None,
                        help="Per-checkpoint backbone_finetuned.ckpt path to load a trained "
                             "GlobalAttention pooling gate from (see load_pool()), aligned with "
                             "--checkpoint; pass '-' for checkpoints that use plain mean "
                             "pooling (every checkpoint before --pool attention existed). "
                             "Usually the same path as --checkpoint itself, since that's where "
                             "train_contrastive.py --pool attention saves pool_state_dict.")
    args = parser.parse_args()
    if args.proj_ckpts is not None:
        assert len(args.proj_ckpts) == len(args.checkpoint), \
            "--proj-ckpts must align 1:1 with --checkpoint (use '-' for none)"
    if args.cfgs is not None:
        assert len(args.cfgs) == len(args.checkpoint), \
            "--cfgs must align 1:1 with --checkpoint (use '-' for default)"
    if args.pool_ckpts is not None:
        assert len(args.pool_ckpts) == len(args.checkpoint), \
            "--pool-ckpts must align 1:1 with --checkpoint (use '-' for mean pooling)"

    output_dir = os.path.expanduser(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    if args.labels is None:
        default_names = ["pretrain", "contrastive", "model3", "model4"]
        args.labels = default_names[:len(args.checkpoint)]
    assert len(args.labels) == len(args.checkpoint)

    print(f"\nLoading URPattern piece: {args.piece}")
    piece_dict = load_piece(args.piece)
    piece_dict = drop_pickup_measure(piece_dict)
    note_to_motif = load_annotations(args.piece)
    if args.beat_len == "auto":
        args.beat_len = dominant_measure_dur(piece_dict)
        print(f"  --beat_len auto -> {args.beat_len} (dominant measure duration)")
    if args.beat_step == "auto":
        args.beat_step = args.beat_len / 2
        print(f"  --beat_step auto -> {args.beat_step} (half of beat_len)")
    print(f"  Measures: {len(piece_dict['measures'])}")
    total_notes = sum(len(m['notes']) for m in piece_dict['measures'])
    annotated = len(note_to_motif)
    print(f"  Notes: {total_notes}  Annotated: {annotated} ({100*annotated/total_notes:.0f}%)")
    unique_motifs = sorted({label for labels in note_to_motif.values() for label in labels})
    print(f"  Motif labels: {unique_motifs}")

    if args.n_notes is not None:
        windows = make_note_count_windows(piece_dict, n_notes=args.n_notes, step=args.n_notes_step)
        sliding = args.n_notes_step is not None and args.n_notes_step != args.n_notes
        window_tag = f"{args.n_notes}note" + ("_sliding" if sliding else "")
        print(f"\n  {args.n_notes}-note windows (step={args.n_notes_step or args.n_notes}): {len(windows)}")
    elif args.beat_len is not None:
        start_time = None
        if args.beat_start_measure is not None:
            start_measure = next(m for m in piece_dict["measures"]
                                  if m.get("num", 1) == args.beat_start_measure)
            start_time = float(start_measure["start"])
        windows = make_beat_windows(piece_dict, beat_len=args.beat_len, step=args.beat_step,
                                     start_time=start_time)
        sliding = args.beat_step is not None and args.beat_step != args.beat_len
        window_tag = f"{args.beat_len}beat" + ("_sliding" if sliding else "")
        print(f"\n  {args.beat_len}-beat windows (step={args.beat_step or args.beat_len}): {len(windows)}")
    else:
        windows = make_windows(piece_dict, bar_len=args.bar_len, step=args.step)
        window_tag = f"{args.bar_len}bar"
        print(f"\n  {args.bar_len}-bar windows: {len(windows)}")

    if args.whole_piece:
        window_tag += "_wholepiece"
    window_bars = [b for b, _ in windows]
    window_snippets = [s for _, s in windows]
    # motif_labels: one blended label per window, kept only for the table/pattern-map
    # display (readability -- showing every part's label per window would clutter
    # both). part_motifs: the part-aware {part: label} dicts actually used for
    # intra/inter-motif similarity scoring in evaluate().
    motif_labels = [dominant_motif(s, note_to_motif, args.min_fraction) for s in window_snippets]
    part_motifs = [dominant_motifs_per_part(s, note_to_motif, args.min_fraction) for s in window_snippets]
    annotated_count = sum(1 for ml in motif_labels if ml >= 0)
    n_parts_seen = len(set(p for pm in part_motifs for p in pm))
    print(f"  Windows with dominant motif: {annotated_count}/{len(windows)}")
    omission_reasons = [label_omission_reason(s, note_to_motif, args.min_fraction) for s in window_snippets]
    n_no_annot = omission_reasons.count("no_annotations")
    n_below_frac = omission_reasons.count("below_min_fraction")
    if n_no_annot or n_below_frac:
        print(f"    omitted: {n_no_annot} with zero annotated notes, "
              f"{n_below_frac} boundary/mixed windows below min_fraction={args.min_fraction}")
    if n_parts_seen > 1:
        print(f"  Polyphonic: {n_parts_seen} distinct parts contribute labels "
              f"(intra/inter-motif scoring is part-aware, pooled across parts)")

    # Show motif distribution
    mc = defaultdict(int)
    for ml in motif_labels:
        mc[ml] += 1
    for lbl in sorted(mc):
        name = f"motif {lbl+1}" if lbl >= 0 else "unannotated"
        print(f"    {name}: {mc[lbl]} windows")

    all_sims = []
    all_clusters = []

    report_path = os.path.join(output_dir, f"{args.piece}_{window_tag}_report.txt")
    with open(report_path, "w") as report_f:
        report_f.write(f"URPattern Motif Eval: {args.piece}  ({window_tag} windows)\n")
        report_f.write(f"Threshold: {args.threshold}  min_fraction: {args.min_fraction}\n\n")

        proj_ckpts = args.proj_ckpts or ["-"] * len(args.checkpoint)
        cfg_paths = args.cfgs or ["-"] * len(args.checkpoint)
        pool_ckpts = args.pool_ckpts or ["-"] * len(args.checkpoint)
        for ckpt_path, label, proj_path, cfg_path, pool_ckpt in zip(
                args.checkpoint, args.labels, proj_ckpts, cfg_paths, pool_ckpts):
            proj = load_proj_head(proj_path) if proj_path != "-" else None
            if proj is not None:
                label = f"{label}+proj"
            pool = load_pool(pool_ckpt) if pool_ckpt != "-" else None
            if pool is not None:
                label = f"{label}+attnpool"
            print(f"\n--- {label}: {ckpt_path} ---")

            emb_cache_path = os.path.join(output_dir, f"{args.piece}_{window_tag}_{label}_embeddings.npy")
            if args.use_cached_embeddings and os.path.exists(emb_cache_path):
                print(f"  Using cached embeddings -> {emb_cache_path}")
                embeddings = np.load(emb_cache_path)
            else:
                model = load_model(ckpt_path, cfg_path=None if cfg_path == "-" else cfg_path)
                if args.whole_piece:
                    results = get_embeddings_whole_piece(model, piece_dict, windows, pool=pool)
                    embeddings = np.array([e if e is not None else np.zeros(256) for _, e in results])
                else:
                    embeddings = []
                    for snippet in window_snippets:
                        emb = get_embedding(model, snippet, pool=pool)
                        embeddings.append(emb if emb is not None else np.zeros(256))
                    embeddings = np.array(embeddings)
                if proj is not None:
                    embeddings = apply_proj_head(proj, embeddings)
                np.save(emb_cache_path, embeddings)
                print(f"  Saved embeddings -> {emb_cache_path} (reuse with --use_cached_embeddings "
                      f"to test different thresholds/centering without re-running the model)")

            sim, intra_sims, inter_sims = evaluate(embeddings, part_motifs, window_bars,
                                                    center=not args.no_center)
            if args.cluster_method == "affinity":
                cluster_labels = affinity_propagation_cluster(sim)
                print(f"  --cluster-method affinity -> {len(set(cluster_labels))} clusters "
                      f"(message-passing, --threshold ignored)")
            else:
                if args.threshold == "auto":
                    threshold = auto_threshold(sim)
                    print(f"  --threshold auto -> {threshold:.4f} (Otsu, this checkpoint's own similarity distribution)")
                elif args.threshold == "silhouette":
                    threshold = silhouette_threshold(sim, linkage_method=args.cluster_method)
                    print(f"  --threshold silhouette -> {threshold:.4f} (best-scoring cutoff by cluster separation, "
                          f"this checkpoint's own similarity distribution)")
                else:
                    threshold = args.threshold
                cluster_labels = cluster_windows(sim, threshold, linkage_method=args.cluster_method)
            all_sims.append(sim)
            all_clusters.append(cluster_labels)

            print_report(args.piece, label, window_bars, motif_labels, cluster_labels,
                         intra_sims, inter_sims, sim=sim, part_motifs=part_motifs)

            # Write to report
            report_f.write(f"[{label}]\n")
            se_intra = se_inter = se_gap = None
            if intra_sims and inter_sims:
                se_intra, se_inter, se_gap = bootstrap_similarity_se(sim, part_motifs)
            if intra_sims:
                tag = f"± {se_intra:.4f}" if se_intra is not None else f"± {np.std(intra_sims):.4f}"
                report_f.write(f"  Intra-motif sim: {np.mean(intra_sims):.4f} {tag}  (n={len(intra_sims)})\n")
            if inter_sims:
                tag = f"± {se_inter:.4f}" if se_inter is not None else f"± {np.std(inter_sims):.4f}"
                report_f.write(f"  Inter-motif sim: {np.mean(inter_sims):.4f} {tag}  (n={len(inter_sims)})\n")
            if intra_sims and inter_sims:
                gap = np.mean(intra_sims) - np.mean(inter_sims)
                report_f.write(f"  Gap: {gap:+.4f} ± {se_gap:.4f}  ({gap/se_gap:.1f} SE from 0)  [window-level bootstrap]\n")
            is_ambiguous = [any(len(label_set) > 1 for label_set in pm.values()) for pm in part_motifs]
            motif_labels_for_ari = [-1 if is_ambiguous[i] else ml for i, ml in enumerate(motif_labels)]
            labeled = [i for i, ml in enumerate(motif_labels_for_ari) if ml >= 0]
            if sum(is_ambiguous):
                report_f.write(f"  ({sum(is_ambiguous)} windows excluded from ARI/pairwise/retrieval as "
                                f"ambiguous -- 2+ overlapping true motifs)\n")
            if len(labeled) >= 2:
                ari = adjusted_rand_score([motif_labels_for_ari[i] for i in labeled],
                                           [cluster_labels[i] for i in labeled])
                report_f.write(f"  ARI (clusters vs true motifs): {ari:+.4f}\n")
                pw = pairwise_classification_metrics([motif_labels_for_ari[i] for i in labeled],
                                                      [cluster_labels[i] for i in labeled])
                report_f.write(f"  Pairwise precision={pw['precision']:.4f} recall={pw['recall']:.4f} "
                                f"F1={pw['f1']:.4f} (tp={pw['tp']} fp={pw['fp']} fn={pw['fn']} tn={pw['tn']})\n")
                retr_rows, n_discovered, k_true = retrieval_metrics(motif_labels_for_ari, cluster_labels)
                report_f.write(f"  Top-{k_true} retrieval: {n_discovered}/{k_true} true motifs discovered\n")
                for r in retr_rows:
                    motif_str = f"motif {r['matched_motif']+1}" if r["matched_motif"] is not None else "no match"
                    report_f.write(f"    #{r['rank']} cluster {r['cluster']} (size={r['size']}): "
                                    f"{motif_str} precision={r['precision']:.2f} recall={r['recall']:.2f}\n")
                macro_rows, macro = macro_cluster_classification_metrics(motif_labels_for_ari, cluster_labels)
                report_f.write(f"  Macro (per-true-motif) precision={macro['precision']:.4f} "
                                f"recall={macro['recall']:.4f} F1={macro['f1']:.4f}\n")
                for r in macro_rows:
                    report_f.write(f"    motif {r['motif']+1} -> cluster {r['matched_cluster']}: "
                                    f"precision={r['precision']:.2f} recall={r['recall']:.2f} F1={r['f1']:.2f}\n")
            # est/occ/thr (Collins/Meredith, via mir_eval.pattern) -- independent of the
            # ARI/pairwise "ambiguous window" exclusion above, since it's built from the
            # raw annotation rows (load_annotation_occurrences) and raw cluster_labels,
            # not motif_labels_for_ari.
            eot = est_occ_thr_metrics(piece_dict, args.piece, window_snippets, cluster_labels)
            if eot is not None:
                report_f.write(
                    f"  Establishment: P={eot['establishment']['precision']:.4f} "
                    f"R={eot['establishment']['recall']:.4f} F={eot['establishment']['f1']:.4f}\n"
                    f"  Occurrence:    P={eot['occurrence']['precision']:.4f} "
                    f"R={eot['occurrence']['recall']:.4f} F={eot['occurrence']['f1']:.4f}\n"
                    f"  Three-layer:   P={eot['three_layer']['precision']:.4f} "
                    f"R={eot['three_layer']['recall']:.4f} F={eot['three_layer']['f1']:.4f}\n"
                )
            report_f.write(f"\n  Window  TrueMotif  Cluster\n")
            for bar, ml, cl in zip(window_bars, motif_labels, cluster_labels):
                report_f.write(f"  {str(bar):>8}  {ml if ml>=0 else '-':>9}  {cl:>7}\n")
            report_f.write("\n")

            # Heatmap per model
            heatmap_path = os.path.join(output_dir, f"{args.piece}_{window_tag}_{label}.png")
            plot_heatmap(sim, window_bars, motif_labels,
                         f"{args.piece} — {label} ({window_tag})",
                         heatmap_path)

            # Pattern map: true motif vs. model cluster, aligned over real time.
            # true_runs cuts the "true motif" row at the real annotation
            # boundaries instead of the window grid, so it stays correct even
            # when the grid is offset from those boundaries (e.g. a pickup
            # measure) -- the "model cluster" row still reflects the window
            # grid, since that's what the model actually saw.
            map_path = os.path.join(output_dir, f"pattern_map_{args.piece}_{window_tag}_{label}.png")
            window_spans = [window_span(s) for s in window_snippets]
            runs = true_motif_runs(piece_dict, note_to_motif)
            plot_pattern_timeline(window_spans, motif_labels, cluster_labels, piece_dict,
                                   args.piece, window_tag, label, map_path, true_runs=runs)

    # Comparison heatmap if multiple checkpoints
    if len(all_sims) > 1:
        cmp_path = os.path.join(output_dir, f"{args.piece}_{window_tag}_comparison.png")
        plot_comparison(all_sims, all_clusters, args.labels, window_bars, motif_labels,
                        f"{args.piece} — pretrain vs contrastive ({window_tag})",
                        cmp_path)

    print(f"\nReport written → {report_path}")


if __name__ == "__main__":
    main()
