#!/usr/bin/env python3
"""
analyze_transforms.py

For one bimmuda song: extract 4-bar windows, apply all pitch + rhythm transforms
(individually and combined), embed with PatternGraph, then produce:
  - t-SNE plot colored by transform type
  - cosine similarity summary (ref vs each transform, per window)

Usage:
  python analyze_transforms.py --song-idx 2 --out-dir ~/transformations/analysis_out/pretraining
"""

from __future__ import annotations
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.manifold import TSNE
from torch_geometric.data import Batch
from torch_geometric.nn import global_mean_pool

# ── paths ───────────────────────────────────────────────────────────────────
RHYTHM_CODE   = Path(_P.RHYTHM_CODE)
PITCH_CODE    = Path(_P.PITCH_CODE)
COMBINED_CODE = Path(_P.COMBINED_CODE)
RAMODEL      = Path(_P.RAMODEL_DIR)
# This MUST match contrastive/train_contrastive.py's own CKPT_PATH -- that
# script is what actually initializes every fine-tuned checkpoint's starting
# backbone, so this default should always point at the same file, not an
# independently-hardcoded copy that can drift. graph_edge_pretrain_dpitch is
# the correct/current pretrain run; the older graph_edge_pretrain/epoch39-...
# (no "_dpitch") is a DIFFERENT, unrelated earlier pretrain run -- using it
# here by mistake once already produced a real bug: a "frozen pretrained
# baseline" comparison job that silently compared the v12 fine-tuned
# checkpoints against the wrong starting point. If train_contrastive.py's
# CKPT_PATH ever changes, update this one to match.
CKPT_PATH    = Path.home() / "runs/graph_edge_pretrain_dpitch/epoch31-step84231-val_loss2.5983.ckpt"
DATASETS_DIR  = Path(_os.path.join(_P.DATA_ROOT, "processed_jsonl_files"))

for p in [RHYTHM_CODE, PITCH_CODE, COMBINED_CODE, str(RAMODEL)]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import rhythm_transform as R
from pattern_graph import pattern_to_data
import pitch_transforms as P
import combined_transforms as C

sys.path.insert(0, str(Path(_P.PREPROCESS_CODE)))
from build_memmap import extract_melody_notes
from generate_bar_snippets import get_key_sig


# ── model loading ────────────────────────────────────────────────────────────

def load_model(device, ckpt_path=None, cfg_path=None):
    from omegaconf import OmegaConf
    from hydra.utils import instantiate

    # NOTE: this default does NOT match CKPT_PATH above (graph_edge_pretrain_dpitch) --
    # it's the older, unrelated graph_edge_pretrain run. Left as-is for backward
    # compatibility with existing regen_cos_summaries_v*.sh calls (their checkpoints'
    # architectures happen to be identical on this config's relevant fields), but
    # anything loading a checkpoint whose backbone architecture actually differs
    # (e.g. the dpitch-fixed v17/v18 backbones, which add a dpitch edge field) MUST
    # pass --cfg pointing at that checkpoint's own matching config.yaml, or the
    # dpitch adapter's weights will silently show up as "unexpected" and be dropped.
    cfg_path = Path(cfg_path) if cfg_path else Path.home() / "runs/graph_edge_pretrain/config.yaml"
    cfg   = OmegaConf.load(cfg_path)
    model = instantiate(cfg.model)
    path  = Path(ckpt_path) if ckpt_path else CKPT_PATH
    ckpt  = torch.load(path, map_location="cpu")
    state = ckpt.get("state_dict", ckpt)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[model] loaded {path.name} (arch: {cfg_path}) — missing={len(missing)} unexpected={len(unexpected)}")
    return model.to(device).eval()


# ── data loading ─────────────────────────────────────────────────────────────

def _get_piece_name(song, song_idx):
    """Extract a human-readable piece name that matches the dataset's own file naming.

    Priority:
      1. Stem of the top-level 'name' path field (matches the actual files on disk
         for bimmuda, bachchorales, barbershop, urmp, pop909cl, melodyhub, cmad)
      2. metadata.piece_name stem (cocopops, nottingham, essen — no 'name' field)
      3. metadata.filename or metadata.song_id
      4. song{idx} fallback
    """
    # 1. name field (may be a full path or a bare identifier)
    name = song.get("name", "")
    if name and name not in ("NO_NAME", ""):
        stem = Path(name).stem
        if stem and stem not in ("NO_NAME", ""):
            return stem

    # 2. metadata fields
    meta = song.get("metadata") or {}
    for key in ("piece_name", "filename", "song_id"):
        val = meta.get(key, "")
        if val:
            return Path(val).stem  # strip extension for piece_name, no-op otherwise

    return f"song{song_idx}"


def _first_full_measure(measures, anacrusis_threshold=0.5):
    """Return index of first measure that is >= anacrusis_threshold of typical duration.

    Skips a pickup/anacrusis bar at the start of a song (e.g. a 1-beat bar
    before the first full 4-beat measure).
    """
    if not measures:
        return 0
    durs    = sorted(float(m.get("dur", 4)) for m in measures)
    typical = durs[len(durs) // 2]  # median
    first   = float(measures[0].get("dur", typical))
    if len(measures) > 1 and first < typical * anacrusis_threshold:
        return 1
    return 0


def pick_best_song(jsonl_path, chunk_bars=4, min_notes=4, min_density=0.5):
    """Return the song index with the most 4-bar windows (fixed, bar-size-independent).

    Always counts windows at chunk_bars=4 so 2-bar and 4-bar runs select the same song.
    min_density: minimum notes-per-beat (notes / (FIXED_BARS * bar_beats)).
    """
    FIXED_BARS = 4
    dataset_prefix = Path(jsonl_path).stem.replace("_processed", "").lower()
    best_idx, best_n = 0, 0
    with Path(jsonl_path).open() as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            song     = json.loads(line)
            measures = song.get("measures", [])
            start    = _first_full_measure(measures)
            durs     = [float(m.get("dur", 4)) for m in measures if m.get("dur")]
            bar_beats = float(sorted(durs)[len(durs) // 2]) if durs else 4.0
            min_notes_density = max(min_notes, min_density * FIXED_BARS * bar_beats)
            melody   = extract_melody_notes(measures, dataset_prefix)
            mnum_to_idx = {int(m.get("num", j)): j for j, m in enumerate(measures)}
            note_midxs  = [mnum_to_idx.get(mnum, -1) for mnum, _ in melody]
            n_windows = sum(
                1 for s in range(start, len(measures) - FIXED_BARS + 1, FIXED_BARS)
                if sum(1 for idx in note_midxs if s <= idx < s + FIXED_BARS) >= min_notes_density
            )
            if n_windows > best_n:
                best_n, best_idx = n_windows, i
    return best_idx, best_n


def pick_best_songs(jsonl_path, n, chunk_bars=4, min_notes=4, min_density=0.5):
    """Return the top-n song indices by window count, as [(idx, n_windows), ...]
    sorted descending. Same counting logic as pick_best_song, generalized to
    return more than one song -- used for multi-song aggregation so cosine-
    similarity/note-stats summaries reflect a real sample of the dataset
    instead of a single (possibly unrepresentative) auto-picked song."""
    FIXED_BARS = 4
    dataset_prefix = Path(jsonl_path).stem.replace("_processed", "").lower()
    counts = []
    with Path(jsonl_path).open() as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            song     = json.loads(line)
            measures = song.get("measures", [])
            start    = _first_full_measure(measures)
            durs     = [float(m.get("dur", 4)) for m in measures if m.get("dur")]
            bar_beats = float(sorted(durs)[len(durs) // 2]) if durs else 4.0
            min_notes_density = max(min_notes, min_density * FIXED_BARS * bar_beats)
            melody   = extract_melody_notes(measures, dataset_prefix)
            mnum_to_idx = {int(m.get("num", j)): j for j, m in enumerate(measures)}
            note_midxs  = [mnum_to_idx.get(mnum, -1) for mnum, _ in melody]
            n_windows = sum(
                1 for s in range(start, len(measures) - FIXED_BARS + 1, FIXED_BARS)
                if sum(1 for idx in note_midxs if s <= idx < s + FIXED_BARS) >= min_notes_density
            )
            if n_windows > 0:
                counts.append((i, n_windows))
    counts.sort(key=lambda t: -t[1])
    return counts[:n]


def load_song_windows(jsonl_path, song_idx, chunk_bars=4, stride_bars=4, min_notes=4, min_density=0.5,
                       max_rest_fraction=0.5, max_rest_fraction_overall=0.8):
    """Return (windows, key_sigs, piece_name, bpm, time_sig, bar_beats) for one song.

    Streams and stops at song_idx instead of parsing the whole file into memory --
    for most datasets the difference is negligible, but melodyhub_processed.jsonl
    is 2.7GB / 250k songs, and parsing every one of them into nested Python objects
    just to then index songs[0] was blowing past available memory on anything but
    a large dedicated sbatch allocation.
    """
    song = None
    with Path(jsonl_path).open() as f:
        seen = 0
        for line in f:
            if not line.strip():
                continue
            if seen == song_idx:
                song = json.loads(line)
                break
            seen += 1
    if song is None:
        raise IndexError(f"song_idx={song_idx} out of range in {jsonl_path} ({seen} songs seen)")
    measures = song.get("measures", [])
    meta     = song.get("metadata") or {}

    raw_name   = _get_piece_name(song, song_idx)
    piece_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in raw_name).strip("_")

    bpm      = meta.get("bpm") or 120
    time_sig = meta.get("time_signature") or "4/4"

    # bar_beats: infer from median measure duration (more robust than parsing time_sig string)
    durs = [float(m.get("dur", 4)) for m in measures if m.get("dur")]
    bar_beats = float(sorted(durs)[len(durs) // 2]) if durs else 4.0

    print(f"[song {song_idx}] {piece_name}  ({len(measures)} measures)  "
          f"bpm={bpm}  time_sig={time_sig}  bar_beats={bar_beats}")

    start_m = _first_full_measure(measures)
    if start_m:
        print(f"[anacrusis] skipping measure 0 (dur={measures[0].get('dur')}, "
              f"typical={bar_beats})")

    dataset_prefix  = Path(jsonl_path).stem.replace("_processed", "").lower()
    mnum_to_measure = {int(m.get("num", j)): m for j, m in enumerate(measures)}

    windows, key_sigs, win_starts = [], [], []
    for s in range(start_m, len(measures) - chunk_bars + 1, stride_bars):
        window  = measures[s : s + chunk_bars]
        melody  = extract_melody_notes(window, dataset_prefix)
        notes   = []
        for mnum, n in melody:
            m       = mnum_to_measure.get(mnum, window[0])
            m_start = float(m.get("start", 0))
            notes.append({
                "pitch": n["pitch"],
                "start": m_start + float(n.get("start", 0)),
                "dur":   n["dur"],
            })
        # min_notes was calibrated for chunk_bars=4 (a flat "4" applied at any window size
        # silently overrode the density formula for smaller windows / non-4/4 songs -- e.g.
        # at chunk_bars=1 in 3/4 time it demanded max(4, 1.5)=4 notes in a single 3-beat bar).
        # Scale it to the same reference so 4-bar behavior is unchanged.
        min_notes_floor = min_notes * (chunk_bars / 4.0)
        min_notes_density = max(min_notes_floor, min_density * chunk_bars * bar_beats)
        if len(notes) < min_notes_density:
            continue
        # dataset.py's real training windows are also filtered by REST FRACTION
        # (sounding-time / measure duration), not just note count -- a handful of
        # short notes crammed into one corner of the window can clear the note-
        # count floor above while still being mostly silence, which training
        # would have rejected but this script previously let through. This is a
        # PER-MEASURE sweep, not a single window-average check: at chunk_bars>1,
        # averaging over the whole window can hide one almost-fully-silent
        # measure sitting in the middle behind mostly-full neighboring measures
        # (e.g. 1 silent + 3 full 4-bar measures averages to 25% rest, clearing
        # even a strict 50% threshold, while that one measure is still a real
        # near-empty bar the model never should have seen). max_rest_fraction_
        # overall is a looser secondary check on the window's total average, on
        # top of (not instead of) the per-measure floor.
        window_beats = chunk_bars * bar_beats
        window_ok = True
        for m in window:
            m_start = float(m.get("start", 0))
            m_dur   = float(m.get("dur", bar_beats)) or bar_beats
            m_note_dur = sum(
                n["dur"] for n in notes
                if m_start <= n["start"] < m_start + m_dur
            )
            m_rest_fraction = max(0.0, 1.0 - m_note_dur / m_dur) if m_dur > 0 else 1.0
            if m_rest_fraction > max_rest_fraction:
                window_ok = False
                break
        if not window_ok:
            continue
        total_note_dur = sum(n["dur"] for n in notes)
        rest_fraction = max(0.0, 1.0 - total_note_dur / window_beats) if window_beats > 0 else 1.0
        if rest_fraction > max_rest_fraction_overall:
            continue
        pat = R.notes_to_pattern(notes)
        windows.append(pat)
        win_starts.append(float(window[0].get("start", 0)))
        ks = window[0].get("key_signature")
        key_sigs.append(get_key_sig(window[0]) if ks is not None else None)

    print(f"[song {song_idx}] {len(windows)} x {chunk_bars}-bar windows")
    return windows, key_sigs, piece_name, bpm, time_sig, bar_beats, win_starts


# ── transforms ───────────────────────────────────────────────────────────────

def _apply_pitch(pat, fn, **kw):
    pitches     = [p for p, r, d in pat]
    new_pitches = fn(pitches, **kw)
    return [(new_pitches[i], pat[i][1], pat[i][2]) for i in range(len(pat))]


def _merge_absolute(pats):
    """Combine windows at their original absolute beat positions (no repositioning).

    Used for ref and pitch-only transforms where rhythmic timing is unchanged.
    Rests and bar structure are preserved exactly as in the source data.
    """
    return sorted(
        [(p, r, d) for pat in pats for p, r, d in pat],
        key=lambda n: n[1],
    )


def _concat_sequential(pats, window_beats, anchors=None):
    """Place windows back-to-back at fixed ``window_beats`` intervals.

    ``anchors[i]``, if provided, is the scaled measure-boundary beat for
    window i — the position that should align with cursor. This preserves
    leading rests before the first note of each window.
    """
    result = []
    cursor = 0.0
    for i, pat in enumerate(pats):
        if not pat:
            cursor += window_beats
            continue
        sorted_p = sorted(pat, key=lambda n: n[1])
        p_start  = anchors[i] if anchors is not None else sorted_p[0][1]
        result.extend((p, cursor + (r - p_start), d) for p, r, d in sorted_p)
        cursor  += window_beats
    return result


def _full_retrograde(pat):
    """Full retrograde ("r"): reverses both pitch order and rhythm via time-reversal.
    new_onset = first_onset + L - (original_onset - first_onset) - duration,
    where L = span from first note onset to last note end.
    Durations are unchanged and overlaps cannot occur if the original has none.
    """
    if not pat:
        return []
    sorted_pat = sorted(pat, key=lambda n: (n[1], n[0]))
    if len(sorted_pat) < 2:
        return list(sorted_pat)
    first_onset = sorted_pat[0][1]
    last_end    = sorted_pat[-1][1] + sorted_pat[-1][2]
    L = last_end - first_onset
    result = [(p, first_onset + L - (r - first_onset) - d, d) for p, r, d in sorted_pat]
    return sorted(result, key=lambda n: n[1])


def _pitch_retrograde(pat):
    """Pitch-only retrograde ("pr"): reverses the sequence of pitches but keeps the
    original onsets/durations (rhythm) untouched."""
    if not pat:
        return []
    s = sorted(pat, key=lambda n: n[1])
    pitches = [p for p, r, d in s][::-1]
    return [(pitches[i], s[i][1], s[i][2]) for i in range(len(s))]


# See contrastive/dataset.py's DI_PA_TT_MAX_OFFSCALE_FRAC comment: di/pa_tt
# both quantize every note to the nearest diatonic scale degree, so a heavily
# chromatic window's "correct" tonal transposition is ambiguous -- gate both
# to windows that are already close to fully diatonic (keep in sync with
# dataset.py's threshold).
DI_PA_TT_MAX_OFFSCALE_FRAC = 0.15


def _offscale_fraction(pitches, key_sig):
    scale = P._build_scale(key_sig)
    if not pitches:
        return 0.0
    n_off = sum(1 for p in pitches if p % 12 not in scale)
    return n_off / len(pitches)


def _apply_di(pat, key_sig, seed):
    """Diatonic inversion using key signature. Returns None if key_sig
    unavailable or the window is too chromatic (see DI_PA_TT_MAX_OFFSCALE_FRAC)."""
    if key_sig is None:
        return None
    pitches = [p for p, r, d in pat]
    if _offscale_fraction(pitches, key_sig) > DI_PA_TT_MAX_OFFSCALE_FRAC:
        return None
    result  = P.di(pitches, key_signature=key_sig)
    if result is None:
        return None
    return [(result[i], pat[i][1], pat[i][2]) for i in range(len(pat))]


def _apply_pa_tt(pat, key_sig, seed):
    """Tonal transposition using key signature. Returns None if key_sig
    unavailable or the window is too chromatic (see DI_PA_TT_MAX_OFFSCALE_FRAC)."""
    if key_sig is None:
        return None
    pitches = [p for p, r, d in pat]
    if _offscale_fraction(pitches, key_sig) > DI_PA_TT_MAX_OFFSCALE_FRAC:
        return None
    n = random.Random(seed).choice([n for n in range(-4, 5) if n != 0])
    result  = P.pa_tt(pitches, key_signature=key_sig, n=n)
    if result is None:
        return None
    return [(result[i], pat[i][1], pat[i][2]) for i in range(len(pat))]


# Each transform takes (pat, seed, key_sig=None). Mirrors the canonical
# registry in contrastive/dataset.py -- keep the two in sync.
TRANSFORMS = {
    # rhythm
    "rt_aug":     lambda pat, seed, key_sig=None: R.rt(pat, alpha=2.0),
    "rt_dim":     lambda pat, seed, key_sig=None: R.rt(pat, alpha=0.5),
    "ra":         lambda pat, seed, key_sig=None: R.ra(pat, seed=seed, grid=1.0/4.0),
    "ra_an":      lambda pat, seed, key_sig=None: R.ra_an(pat, seed=seed, grid=1.0/4.0),
    "ra_off":     lambda pat, seed, key_sig=None: R.ra_off(pat, seed=seed, grid=1.0/4.0),
    # pitch
    "sp_pt":      lambda pat, seed, key_sig=None: _apply_pitch(
        pat, P.sp_pt, k=random.Random(seed).choice([k for k in range(-12, 13) if k != 0])),
    "r":          lambda pat, seed, key_sig=None: _full_retrograde(pat),
    "pr":         lambda pat, seed, key_sig=None: _pitch_retrograde(pat),
    "ci":         lambda pat, seed, key_sig=None: _apply_pitch(pat, P.ci),
    "pa":         lambda pat, seed, key_sig=None: _apply_pitch(pat, P.pa, seed=seed, key_signature=key_sig),
    "pa_chromatic": lambda pat, seed, key_sig=None: _apply_pitch(pat, P.pa, seed=seed, key_signature=None),
    "pa_tt":      lambda pat, seed, key_sig=None: _apply_pa_tt(pat, key_sig, seed),
    "di":         lambda pat, seed, key_sig=None: _apply_di(pat, key_sig, seed),
    # combined (rhythm + scoped pitch alteration / inversion + alteration)
    "pa_ra_an":   lambda pat, seed, key_sig=None: C.pa_ra_an(pat, seed=seed, key_signature=key_sig),
    "rt_ra":      lambda pat, seed, key_sig=None: C.rt_ra(pat, seed=seed),
    "ci_pa":      lambda pat, seed, key_sig=None: C.ci_pa(pat, seed=seed, key_signature=key_sig),
    "di_pa":      lambda pat, seed, key_sig=None: C.di_pa(pat, seed=seed, key_signature=key_sig),
    # fragmentation (returns None below the note floor -- expected on short
    # 1-bar windows, meaningful on 2/4-bar parents)
    "fr_seq":        lambda pat, seed, key_sig=None: C.fr_seq(pat, seed=seed, key_signature=key_sig),
    "fr_single":     lambda pat, seed, key_sig=None: C.fr_single(pat, seed=seed, key_signature=key_sig),
    "fr_trunc_head": lambda pat, seed, key_sig=None: C.fr_trunc_head(pat, seed=seed, key_signature=key_sig),
    "fr_trunc_tail": lambda pat, seed, key_sig=None: C.fr_trunc_tail(pat, seed=seed, key_signature=key_sig),
}

# Transforms whose result depends on key_signature -- used only for logging
# ("how many transforms did this song's missing key_sig affect") since every
# transform above already self-guards (returns None) when key_sig is required
# and unavailable.
KEY_SIG_TRANSFORMS = {"pa_tt", "di", "pa", "pa_ra_an", "ci_pa", "di_pa"}

TRANSFORM_COLORS = {
    "ref":         "#333333",
    "rt_aug":      "#e6194b",
    "rt_dim":      "#f58231",
    "ra":          "#ffe119",
    "ra_an":       "#bfef45",
    "ra_off":      "#aaffc3",
    "sp_pt":       "#3cb44b",
    "r":           "#42d4f4",
    "pr":          "#469990",
    "ci":          "#000075",
    "pa":          "#4363d8",
    "pa_chromatic": "#6a89cc",
    "pa_tt":       "#911eb4",
    "di":          "#f032e6",
    "pa_ra_an":    "#9a6324",
    "rt_ra":       "#808000",
    "ci_pa":       "#e6beff",
    "di_pa":       "#fabed4",
    "fr_seq":        "#a9a9a9",
    "fr_single":     "#dcbeff",
    "fr_trunc_head": "#800000",
    "fr_trunc_tail": "#ffd8b1",
}


# ── embedding ────────────────────────────────────────────────────────────────

@torch.no_grad()
def load_pool(ckpt_path, hidden=128, device="cpu"):
    """Load a trained GlobalAttention pooling gate from a backbone_finetuned.ckpt
    saved with --pool attention (see contrastive/train_contrastive.py). Returns
    None if the checkpoint has no 'pool_state_dict' key (every checkpoint
    before --pool existed, and any run that used the mean-pooling default) --
    callers must treat None as "fall back to mean pooling", not an error.
    Mirrors urpattern_eval.py's load_pool()/pool_embedding() -- duplicated
    here rather than imported since this script lives in a separate
    directory tree with its own sys.path setup.
    """
    ckpt = torch.load(Path(ckpt_path).expanduser(), map_location="cpu", weights_only=False)
    state = ckpt.get("pool_state_dict")
    if state is None:
        return None
    from torch_geometric.nn import GlobalAttention
    pool = GlobalAttention(gate_nn=torch.nn.Linear(hidden, 1))
    pool.load_state_dict(state)
    pool.eval()
    pool.to(device)
    return pool


def embed(model, patterns, device, bar_beats=4.0, batch_size=128, pool=None):
    """pool=None -> mean pooling (default, unchanged); pool=<GlobalAttention
    from load_pool> -> attention pooling matching how the checkpoint was
    trained (see --pool-ckpt)."""
    all_embs = []
    for start in range(0, len(patterns), batch_size):
        batch_pats = patterns[start : start + batch_size]
        datas = [pattern_to_data(
                     [(pitch, onset - min(o for _,o,_ in p), dur) for pitch, onset, dur in p],
                     bar_beats=bar_beats)
                 for p in batch_pats]
        batch = Batch.from_data_list(datas).to(device)
        h     = model._shared_step(batch, infer=True)["h"]
        if pool is not None:
            with torch.no_grad():
                pooled = pool(h, batch.batch, size=batch.num_graphs)
        else:
            pooled = global_mean_pool(h, batch.batch)
        all_embs.append(pooled.detach().cpu().numpy())
    return np.concatenate(all_embs, axis=0).astype(np.float32)


# ── cosine similarity ─────────────────────────────────────────────────────────

def cosine_sim(a, b):
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
    return (a * b).sum(axis=1)


# ── note stats ────────────────────────────────────────────────────────────────

def pattern_stats(pat):
    """Compute a dict of musical features for one pattern."""
    pitches  = np.array([p for p, _, _ in pat])
    onsets   = np.array([r for _, r, _ in pat])
    durs     = np.array([d for _, _, d in pat])
    n        = len(pat)
    span     = onsets[-1] - onsets[0] if n > 1 else 1.0

    iois = np.diff(onsets) if n > 1 else np.array([0.0])
    pitch_intervals = np.abs(np.diff(pitches)) if n > 1 else np.array([0.0])

    # pitch entropy (over pitch classes)
    pcs      = pitches % 12
    counts   = np.bincount(pcs, minlength=12).astype(float)
    probs    = counts / counts.sum()
    entropy  = -np.sum(probs * np.log2(probs + 1e-12))

    return {
        "n_notes":      n,
        "pitch_mean":   pitches.mean(),
        "pitch_std":    pitches.std(),
        "pitch_range":  int(pitches.max() - pitches.min()),
        "pitch_entropy": entropy,
        "dur_mean":     durs.mean(),
        "dur_std":      durs.std(),
        "ioi_mean":     iois.mean(),
        "ioi_std":      iois.std(),
        "pitch_interval_mean": pitch_intervals.mean(),
        "pitch_interval_std":  pitch_intervals.std(),
        "note_density": n / (span + 1e-9),  # notes per beat
    }


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl",       type=Path, required=True,
                        help="path to processed JSONL dataset file")
    parser.add_argument("--song-idx",    type=int, default=None,
                        help="song index to use (default: auto-pick song with most windows). "
                             "Ignored if --num-songs is set.")
    parser.add_argument("--num-songs",   type=int, default=None,
                        help="aggregate over the top-N songs by window count instead of "
                             "a single auto-picked song (recommended: match the training "
                             "pool size, e.g. 40, so these numbers reflect what the model "
                             "actually trained on rather than one arbitrary song).")
    parser.add_argument("--chunk-bars",  type=int, default=4)
    parser.add_argument("--stride-bars", type=int, default=None,
                        help="default: matches --chunk-bars (dense, non-overlapping tiling). "
                             "Set smaller than --chunk-bars for overlapping windows. Previously "
                             "hardcoded to 4 regardless of --chunk-bars, which silently made "
                             "1-bar/2-bar runs skip 3-of-4 / 1-of-2 windows (same spacing as "
                             "4-bar, since stride -- not chunk size -- controls window spacing).")
    parser.add_argument("--save-midi",   action="store_true", default=False,
                        help="save ref windows as individual MIDI files (one per window)")
    parser.add_argument("--min-density", type=float, default=0.5,
                        help="minimum notes per beat to keep a window (default 0.5)")
    parser.add_argument("--min-notes", type=int, default=4,
                        help="floor on notes per window, calibrated at chunk_bars=4 and "
                             "scaled proportionally for other window sizes (e.g. floor=1 "
                             "at chunk_bars=1). Previously a flat, unscaled 4 that silently "
                             "overrode the density formula for small windows / non-4/4 songs.")
    parser.add_argument("--max-rest-fraction", type=float, default=0.5,
                        help="reject a window if its FIRST measure alone is more than this "
                             "fraction silent (default 0.5) -- catches a window that opens on "
                             "a long silent lead-in/pickup. Previously this script only "
                             "filtered by note COUNT, which let through windows training would "
                             "have rejected as too rest-heavy -- a handful of notes crammed "
                             "into one corner of the window clears a note-count floor but not "
                             "a sounding-time one.")
    parser.add_argument("--max-rest-fraction-overall", type=float, default=0.8,
                        help="reject a window if more than this fraction of its FULL beat-span "
                             "is silence (default 0.8, looser than --max-rest-fraction). A flat "
                             "single 50%% threshold over the whole window rejected windows from "
                             "naturally phrase-y, pause-heavy genres (e.g. solo vocal lines like "
                             "pop909) far more than continuously-textured ones (bachchorales/ "
                             "barbershop) even when the first measure itself was fine.")
    parser.add_argument("--seed",        type=int, default=0)
    parser.add_argument("--device",      default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir",     type=Path,
                        default=Path.home() / "transformations" / "analysis_out" / "pretraining")
    parser.add_argument("--ckpt",        type=Path, default=None,
                        help="backbone checkpoint to use (default: pretrained CKPT_PATH)")
    parser.add_argument("--cfg",         type=Path, default=None,
                        help="config.yaml matching --ckpt's backbone architecture (default: "
                             "graph_edge_pretrain/config.yaml). Required to differ from the "
                             "default for any checkpoint whose architecture doesn't match that "
                             "config, e.g. dpitch-fixed backbones (v17/v18) need "
                             "~/runs/graph_edge_pretrain_dpitch_fixed/config.yaml.")
    parser.add_argument("--pool-ckpt",   type=Path, default=None,
                        help="backbone_finetuned.ckpt to load a trained GlobalAttention pooling "
                             "gate from (see load_pool()). Default: mean pooling, which is WRONG "
                             "for any checkpoint trained with --pool attention (v19) -- it would "
                             "silently ignore the trained gate. Usually the same path as --ckpt.")
    args = parser.parse_args()
    if args.stride_bars is None:
        args.stride_bars = args.chunk_bars

    dataset_name = args.jsonl.stem.replace("_processed", "")
    out_dir = args.out_dir / dataset_name
    cos_dir  = out_dir / "cosine_similarity"
    stats_dir = out_dir / "note_stats"
    tsne_dir = out_dir / f"{args.chunk_bars}bar_tsne"
    for d in [out_dir, cos_dir, stats_dir, tsne_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # ── pick song(s) ──────────────────────────────────────────────────────────
    if args.num_songs is not None:
        song_list = pick_best_songs(args.jsonl, args.num_songs, chunk_bars=args.chunk_bars,
                                     min_density=args.min_density, min_notes=args.min_notes)
        song_indices = [idx for idx, _ in song_list]
        print(f"[auto] picked top {len(song_indices)} songs by window count: "
              f"{[n for _, n in song_list]}")
    else:
        song_idx = args.song_idx
        if song_idx is None:
            song_idx, n_win = pick_best_song(args.jsonl, chunk_bars=args.chunk_bars,
                                             min_density=args.min_density, min_notes=args.min_notes)
            print(f"[auto] picked song {song_idx} ({n_win} windows)")
        song_indices = [song_idx]

    # ── load windows + build (window, transform) pairs + embed, per song ──────
    # Embedding is done per-song, not once over the pooled patterns: bar_beats
    # varies by song and embed() applies one bar_beats value to every pattern
    # it's given, so pooling patterns from songs with different bar_beats into
    # one call would silently apply the wrong positional/graph features to
    # some of them.
    model = load_model(args.device, ckpt_path=args.ckpt, cfg_path=args.cfg)
    pool = load_pool(args.pool_ckpt, device=args.device) if args.pool_ckpt is not None else None
    if args.pool_ckpt is not None and pool is None:
        print(f"[pool] WARNING: {args.pool_ckpt} has no pool_state_dict -- falling back to mean pooling")
    elif pool is not None:
        print(f"[pool] loaded attention pooling gate from {args.pool_ckpt}")

    transform_names = ["ref"] + list(TRANSFORMS.keys())
    # compiled_pats[tname]: patterns pooled across all songs, absolute onsets
    # relative to each pattern's OWN window (only meaningful/used for MIDI
    # export, which is single-song-only below).
    compiled_pats = {t: [] for t in transform_names}
    RT_NAMES = {"rt_aug", "rt_dim", "rt_ra"}  # first step scales durations -- needs window-clipped input

    all_patterns, labels_transform, labels_window, labels_song = [], [], [], []
    embs_parts = []
    global_w_idx = 0
    n_key_windows_total, n_windows_total = 0, 0
    piece_name, bpm, time_sig, bar_beats = None, None, None, None  # last song's, used for single-song titling/MIDI export
    for song_idx in song_indices:
        windows, key_sigs, piece_name, bpm, time_sig, bar_beats, win_starts = load_song_windows(
            args.jsonl, song_idx, min_density=args.min_density, min_notes=args.min_notes,
            chunk_bars=args.chunk_bars,
            stride_bars=args.stride_bars,
            max_rest_fraction=args.max_rest_fraction,
            max_rest_fraction_overall=args.max_rest_fraction_overall,
        )
        if not windows:
            continue
        n_windows_total += len(windows)
        n_key_windows_total += sum(1 for k in key_sigs if k is not None)

        song_id = piece_name
        song_patterns, song_labels_t, song_labels_w, song_labels_s = [], [], [], []
        for local_w_idx, (ref, key_sig) in enumerate(zip(windows, key_sigs)):
            seed = args.seed + global_w_idx
            # Clip note durations to window boundary before RT so scaled notes
            # don't overflow into the next window slot in _concat_sequential.
            window_end = win_starts[local_w_idx] + args.chunk_bars * bar_beats
            ref_clipped = [(p, r, min(d, window_end - r)) for p, r, d in ref]
            for tname in transform_names:
                try:
                    if tname in RT_NAMES:
                        pat = TRANSFORMS[tname](ref_clipped, seed, key_sig)
                    elif tname == "ref":
                        pat = ref
                    else:
                        pat = TRANSFORMS[tname](ref, seed, key_sig)
                    if pat is None or not pat:
                        continue
                except Exception as e:
                    print(f"  skip song{song_idx} w{local_w_idx} {tname}: {e}")
                    continue
                compiled_pats[tname].append(pat)
                song_patterns.append(pat)
                song_labels_t.append(tname)
                song_labels_w.append(global_w_idx)
                song_labels_s.append(song_id)
            global_w_idx += 1

        if not song_patterns:
            continue
        song_embs = embed(model, song_patterns, args.device, bar_beats=bar_beats, pool=pool)
        embs_parts.append(song_embs)
        all_patterns.extend(song_patterns)
        labels_transform.extend(song_labels_t)
        labels_window.extend(song_labels_w)
        labels_song.extend(song_labels_s)

    if not all_patterns:
        print("No valid windows found.")
        return

    embs = np.concatenate(embs_parts, axis=0)
    print(f"[embed] shape={embs.shape}")

    has_key = n_key_windows_total > 0
    print(f"[key_sig] {'available' if has_key else 'not available'} "
          f"({n_key_windows_total}/{n_windows_total} windows across {len(song_indices)} song(s)) — "
          f"{sorted(KEY_SIG_TRANSFORMS)} {'run normally' if has_key else 'return None (skipped) for every window'}")

    # ── note stats for ref windows ────────────────────────────────────────────
    ref_stats = [pattern_stats(pat) for pat, t in zip(all_patterns, labels_transform)
                 if t == "ref"]
    stat_keys = list(ref_stats[0].keys())
    stats_arr = {k: np.array([s[k] for s in ref_stats]) for k in stat_keys}

    with (stats_dir / f"{args.chunk_bars}bar_note_stats.tsv").open("w") as f:
        f.write("window\t" + "\t".join(stat_keys) + "\n")
        for i, s in enumerate(ref_stats):
            f.write(f"{i}\t" + "\t".join(f"{s[k]:.4f}" for k in stat_keys) + "\n")

    print(f"[embed] {len(all_patterns)} patterns ({n_windows_total} windows x "
          f"{len(transform_names)} transforms, {len(song_indices)} song(s))")

    labels_transform = np.array(labels_transform)
    labels_window    = np.array(labels_window)
    active_transforms = [t for t in TRANSFORMS if (labels_transform == t).sum() > 0]

    # ── cosine similarity vs ref ──────────────────────────────────────────────
    # Both raw and mean-centered: raw cosine similarity is inflated by a shared
    # direction common to nearly all of a song's windows (see
    # centering_gap_analysis.py's docstring for the full explanation), which
    # makes every transform's raw similarity read uniformly high regardless of
    # how much the transform actually changed the window. Centering (subtract
    # this song's own ref-pool mean from both the ref and transformed vectors
    # before comparing) removes that shared direction. Previously this script
    # only ever wrote the raw numbers -- centering_gap_analysis.py computed
    # centered values downstream, but that's a separate, optional analysis step;
    # every song run (including the multi-song batches) should have centered
    # numbers available directly, not just single-song runs someone remembered
    # to also run centering_gap_analysis.py on.
    ref_mask = labels_transform == "ref"
    ref_embs = embs[ref_mask]
    ref_mean = ref_embs.mean(axis=0)
    ref_embs_c = ref_embs - ref_mean
    # Matched by window id, not position: a transform that skips some windows
    # (key-dependent transforms with no key, fragmentation below its note
    # floor) produces fewer embeddings than ref, with gaps. Truncating ref to
    # len(t_embs) and pairing positionally (the old behavior) silently
    # compares window i's ref against window i+k's transform output once k
    # windows have been skipped -- two unrelated windows. This disproportionately
    # wrecked the highest-skip-rate transforms (fragmentation, di/pa_tt before
    # they had reliable keys), understating their real invariance.
    ref_by_window = dict(zip(labels_window[ref_mask], ref_embs))

    print("\n── Cosine similarity (ref vs transform), mean ± std (raw | centered) ──")
    cos_results = {}
    for tname in active_transforms:
        mask = labels_transform == tname
        if mask.sum() == 0:
            continue
        t_windows = labels_window[mask]
        t_embs    = embs[mask]
        matched_ref_embs   = np.stack([ref_by_window[w] for w in t_windows])
        matched_ref_embs_c = matched_ref_embs - ref_mean
        t_embs_c = t_embs - ref_mean
        sims   = cosine_sim(matched_ref_embs, t_embs)
        sims_c = cosine_sim(matched_ref_embs_c, t_embs_c)
        cos_results[tname] = (sims, sims_c)
        print(f"  {tname:15s}  {sims.mean():.4f} ± {sims.std():.4f}   |   {sims_c.mean():.4f} ± {sims_c.std():.4f}")

    with (cos_dir / f"{args.chunk_bars}bar_cosine_similarity.tsv").open("w") as f:
        f.write("transform\tmean_cos\tstd_cos\tmean_cos_centered\tstd_cos_centered\n")
        for tname, (sims, sims_c) in cos_results.items():
            f.write(f"{tname}\t{sims.mean():.6f}\t{sims.std():.6f}\t"
                     f"{sims_c.mean():.6f}\t{sims_c.std():.6f}\n")

    # ── t-SNE ────────────────────────────────────────────────────────────────
    print("\n[tsne] fitting...")
    perplexity = min(30, len(all_patterns) // 4)
    tsne   = TSNE(n_components=2, perplexity=perplexity, random_state=args.seed, max_iter=1000)
    coords = tsne.fit_transform(embs)
    pfx    = f"{args.chunk_bars}bar"
    title  = (f"{dataset_name} song {song_indices[0]}, {args.chunk_bars}-bar windows"
              if len(song_indices) == 1 else
              f"{dataset_name}, {len(song_indices)} songs, {args.chunk_bars}-bar windows")

    # plot 1: colored by transform
    fig, ax = plt.subplots(figsize=(12, 9))
    for tname in transform_names:
        mask = labels_transform == tname
        if mask.sum() == 0:
            continue
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   c=TRANSFORM_COLORS[tname], label=tname,
                   marker="D" if tname == "ref" else "o",
                   s=60 if tname == "ref" else 30, alpha=0.8, linewidths=0)
    ax.legend(loc="best", fontsize=8, ncol=2)
    ax.set_title(f"t-SNE: {title}\ncolored by transform ({n_windows_total} windows)")
    ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
    fig.tight_layout()
    fig.savefig(tsne_dir / f"{pfx}_tsne_by_transform.png", dpi=150)
    plt.close(fig)

    # plot 2: ref windows colored by position + labeled by window number
    fig, ax = plt.subplots(figsize=(12, 9))
    ref_coords  = coords[ref_mask]
    ref_windows = labels_window[ref_mask]
    sc = ax.scatter(ref_coords[:, 0], ref_coords[:, 1],
                    c=ref_windows, cmap="viridis", s=80, alpha=0.9, zorder=2)
    plt.colorbar(sc, ax=ax, label=f"Window index ({args.chunk_bars}-bar position in song)")
    for xy, w in zip(ref_coords, ref_windows):
        ax.annotate(str(w), xy, fontsize=7, ha="center", va="center",
                    color="white", fontweight="bold", zorder=3)
    ax.set_title(f"t-SNE: ref windows — position in song\n{title}")
    ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
    fig.tight_layout()
    fig.savefig(tsne_dir / f"{pfx}_tsne_ref_by_window.png", dpi=150)
    plt.close(fig)

    # plot 3: per-transform displacement from ref
    ncols = 3
    nrows = (len(active_transforms) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = axes.flatten()
    for ax_i, tname in enumerate(active_transforms):
        ax = axes[ax_i]
        ax.scatter(coords[ref_mask, 0], coords[ref_mask, 1],
                   c="#cccccc", s=20, alpha=0.5, label="ref")
        tmask = labels_transform == tname
        ax.scatter(coords[tmask, 0], coords[tmask, 1],
                   c=TRANSFORM_COLORS[tname], s=30, alpha=0.8, label=tname)
        # matched by window id (see the cosine-similarity fix above) so the
        # displacement line for a skip-prone transform connects each window
        # to its OWN ref point, not whichever ref happens to share its position
        # in the (gap-having) transform array
        coords_by_window = dict(zip(labels_window[ref_mask], coords[ref_mask]))
        t_windows = labels_window[tmask]
        t_xy      = coords[tmask]
        for j, w in enumerate(t_windows):
            ref_xy_j = coords_by_window[w]
            ax.plot([ref_xy_j[0], t_xy[j, 0]], [ref_xy_j[1], t_xy[j, 1]],
                    color=TRANSFORM_COLORS[tname], alpha=0.25, linewidth=0.8)
        cos_str = f"cos={cos_results[tname][0].mean():.3f}" if tname in cos_results else ""
        ax.set_title(f"{tname}  {cos_str}", fontsize=10)
        ax.legend(fontsize=7)
        ax.set_xticks([]); ax.set_yticks([])
    for ax_i in range(len(active_transforms), len(axes)):
        axes[ax_i].set_visible(False)
    fig.suptitle(f"{title}: ref (grey) → each transform", fontsize=12)
    fig.tight_layout()
    fig.savefig(tsne_dir / f"{pfx}_tsne_per_transform.png", dpi=150)
    plt.close(fig)

    # individual per-transform images
    pt_dir = tsne_dir / "per_transform"
    pt_dir.mkdir(exist_ok=True)
    for tname in active_transforms:
        fig_t, ax_t = plt.subplots(figsize=(5, 4))
        ax_t.scatter(coords[ref_mask, 0], coords[ref_mask, 1],
                     c="#cccccc", s=20, alpha=0.5, label="ref")
        tmask = labels_transform == tname
        ax_t.scatter(coords[tmask, 0], coords[tmask, 1],
                     c=TRANSFORM_COLORS[tname], s=30, alpha=0.8, label=tname)
        coords_by_window = dict(zip(labels_window[ref_mask], coords[ref_mask]))
        t_windows = labels_window[tmask]
        t_xy      = coords[tmask]
        for j, w in enumerate(t_windows):
            ref_xy_j = coords_by_window[w]
            ax_t.plot([ref_xy_j[0], t_xy[j, 0]], [ref_xy_j[1], t_xy[j, 1]],
                      color=TRANSFORM_COLORS[tname], alpha=0.25, linewidth=0.8)
        cos_str = f"cos={cos_results[tname][0].mean():.3f}" if tname in cos_results else ""
        ax_t.set_title(f"{tname}  {cos_str}", fontsize=10)
        ax_t.legend(fontsize=7)
        ax_t.set_xticks([]); ax_t.set_yticks([])
        fig_t.tight_layout()
        fig_t.savefig(pt_dir / f"{tname}.png", dpi=150)
        plt.close(fig_t)

    # plot 4: ref windows colored by each note stat
    ncols = 5
    nrows = (len(stat_keys) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = axes.flatten()
    for ax_i, key in enumerate(stat_keys):
        ax   = axes[ax_i]
        vals = stats_arr[key]
        sc   = ax.scatter(ref_coords[:, 0], ref_coords[:, 1],
                          c=vals, cmap="plasma", s=50, alpha=0.9)
        plt.colorbar(sc, ax=ax)
        ax.set_title(key, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    for ax_i in range(len(stat_keys), len(axes)):
        axes[ax_i].set_visible(False)
    fig.suptitle(f"{title}: ref windows colored by note stats", fontsize=12)
    fig.tight_layout()
    fig.savefig(tsne_dir / f"{pfx}_tsne_by_stats.png", dpi=150)
    plt.close(fig)

    # individual by-stat images
    bs_dir = tsne_dir / "by_stats"
    bs_dir.mkdir(exist_ok=True)
    for key in stat_keys:
        fig_s, ax_s = plt.subplots(figsize=(5, 4))
        vals = stats_arr[key]
        sc_s = ax_s.scatter(ref_coords[:, 0], ref_coords[:, 1],
                            c=vals, cmap="plasma", s=50, alpha=0.9)
        plt.colorbar(sc_s, ax=ax_s)
        ax_s.set_title(key, fontsize=10)
        ax_s.set_xticks([]); ax_s.set_yticks([])
        fig_s.tight_layout()
        fig_s.savefig(bs_dir / f"{key}.png", dpi=150)
        plt.close(fig_s)

    print(f"[saved] {pfx}_tsne_*.png")

    np.save(out_dir / f"{pfx}_embeddings.npy", embs)
    np.save(out_dir / f"{pfx}_labels_transform.npy", labels_transform)
    np.save(out_dir / f"{pfx}_labels_window.npy", labels_window)
    np.save(out_dir / f"{pfx}_labels_song.npy", labels_song)

    # ── MIDIs: conjoined full song + per-window ref files in windows/ ────────
    if args.save_midi and len(song_indices) > 1:
        print("[save-midi] skipped -- MIDI export is single-song only "
              "(bpm/time_sig/piece_name are one song's values); use --song-idx "
              "instead of --num-songs if you need MIDI output.")
    elif args.save_midi:
        midi_dir = out_dir / f"{args.chunk_bars}bar_midis"
        win_dir  = midi_dir / "windows"
        win_dir.mkdir(parents=True, exist_ok=True)

        ref_pats = compiled_pats.get("ref", [])
        n_saved  = 0

        for w_idx, pat in enumerate(ref_pats):
            fname = f"{dataset_name}_{piece_name}_window{w_idx:03d}.mid"
            R.pattern_to_midi(pat, win_dir / fname,
                              anchor_zero=True, tempo=int(bpm), time_sig=time_sig)
            n_saved += 1

        # conjoined ref: all windows at their absolute positions
        if ref_pats:
            full_pat = _merge_absolute(ref_pats)
            R.pattern_to_midi(full_pat,
                              midi_dir / f"{dataset_name}_{piece_name}_full.mid",
                              anchor_zero=True, tempo=int(bpm), time_sig=time_sig)

        print(f"[saved] {args.chunk_bars}bar_midis/  "
              f"full.mid + windows/ ({n_saved} files)")

    print(f"\n[done] outputs in {out_dir}")


if __name__ == "__main__":
    main()
