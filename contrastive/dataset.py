"""
dataset.py

ContrastiveGraphDataset: pre-loads all windows from all JSONL files and
returns (anchor_graph, positive_graph) pairs on-the-fly with a random
transform applied as the positive view.

Optionally supports padded local context (pad_beats / pad_bars): each window
graph also includes real, untransformed notes from neighboring bars so the
backbone has the ~4-bar reach its edge-building (build_candidates's
clip_dbar=4) expects. Only the transform is applied to the core window's own
notes -- padding notes are identical between anchor and positive, so there is
no need to track how a transform (e.g. retrograde) reorders notes: whichever
order the core notes come out in, they are still all core=True and the
padding notes are still all core=False. A `core_mask` node attribute marks
which nodes are core so pooling (module.py) can average over only those.

WholePieceContrastiveDataset is the whole-piece variant: instead of building
one padded graph per window (which would mean re-encoding heavily
overlapping context once per window -- quadratic in the number of windows
per song), it builds ONE real full-piece graph and ONE full-piece graph
where every window's core bars are independently transformed, per song. The
backbone encodes each of those exactly once; per-window embeddings are
sliced out of the resulting node embeddings afterward and pooled.
"""

from __future__ import annotations
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import paths as _P  # noqa: E402
_P.add_code_paths()

import collections
import json
import math
import random
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch, Data

RHYTHM_CODE   = Path(_P.RHYTHM_CODE)
PITCH_CODE    = Path(_P.PITCH_CODE)
COMBINED_CODE = Path(_P.COMBINED_CODE)
RAMODEL       = Path(_P.RAMODEL_DIR)
PREPROCESS    = Path(_P.PREPROCESS_CODE)

for p in [str(RHYTHM_CODE), str(PITCH_CODE), str(COMBINED_CODE), str(RAMODEL), str(PREPROCESS)]:
    if p not in sys.path:
        sys.path.insert(0, p)

import rhythm_transform as R
import pitch_transforms as P
import combined_transforms as C
from pattern_graph import pattern_to_data
from build_memmap import extract_melody_notes
from generate_bar_snippets import get_key_sig


# ── transforms ──────────────────────────────────────────────────────────────

def _apply_pitch(pat, fn, **kw):
    pitches     = [p for p, r, d in pat]
    new_pitches = fn(pitches, **kw)
    return [(new_pitches[i], pat[i][1], pat[i][2]) for i in range(len(pat))]


def _full_retrograde(pat):
    """Full retrograde: reverses both pitch order and rhythm (each note's
    onset mirrors about the pattern's midpoint, durations carried along)."""
    if not pat:
        return []
    s = sorted(pat, key=lambda n: n[1])
    first, last_end = s[0][1], s[-1][1] + s[-1][2]
    L = last_end - first
    return sorted([(p, first + L - (r - first) - d, d) for p, r, d in s], key=lambda n: n[1])


def _pitch_retrograde(pat):
    """Pitch-only retrograde: reverses the sequence of pitches but keeps the
    original onsets/durations (rhythm) untouched."""
    if not pat:
        return []
    s = sorted(pat, key=lambda n: n[1])
    pitches = [p for p, r, d in s][::-1]
    return [(pitches[i], s[i][1], s[i][2]) for i in range(len(s))]


# di/pa_tt both quantize every note to the nearest diatonic scale degree
# before transposing/inverting (pitch_transforms.py's _scale_degree). A
# chromatic note (passing tone, borrowed chord, blue note) gets snapped
# to a scale tone it was never really "on", distorting contour -- and the
# more such notes a window has, the more that distortion compounds. Rather
# than change the quantization math itself (which would change what the
# transform musically means), gate these two transforms to windows that
# are already close to fully diatonic: a heavily chromatic window's
# "correct" tonal transposition is ambiguous anyway, so it's more honest
# to fall back to a different transform (via the same None-return
# convention used for key_sig is None) than to force a distorted positive.
DI_PA_TT_MAX_OFFSCALE_FRAC = 0.15


def _sample_octave_weighted(seed, normal_max, octave_value, octave_prob=0.2):
    """Sample a transposition amount k, with a deliberately boosted chance
    of hitting exactly `octave_value` (a full octave -- 12 semitones for
    sp_pt, 7 scale degrees for pa_tt). Motivated by a confirmed case (Bach
    Invention 1's opening subject/answer, an exact octave apart) that v19
    failed to recognize as the same motif: sp_pt's original uniform sampling
    over -12..12 gave exact-octave shifts only 2/24 (~8%) of draws, and
    pa_tt's original range (-4..4) never reached a full octave (n=7) at all.
    With probability octave_prob, returns +/-octave_value (50/50 direction);
    otherwise returns a uniform draw from +/-1..normal_max (the transform's
    original, unextended range) -- so the existing non-octave distribution
    is untouched, and the octave case is a genuinely new, boosted-probability
    branch rather than a silent widening of what "normal" transposition
    means for this transform.
    """
    rng = random.Random(seed)
    if rng.random() < octave_prob:
        return rng.choice([-octave_value, octave_value])
    return rng.choice([k for k in range(-normal_max, normal_max + 1) if k != 0])

# Universal per-window register jitter (see ContrastiveGraphDataset.__getitem__
# / its register_jitter_max_semitones constructor arg, off=0 by default so
# existing scripts stay reproducible unless they opt in): a shared chromatic
# semitone shift applied to BOTH anchor and positive, on top of whichever
# named transform (if any) already ran. Recommended magnitude well under an
# octave -- +-4, matching pa_tt's own step range -- and purely additive
# (sp_pt's mechanism, not pa_tt/di's lossy scale-degree quantization) so it
# never distorts what the drawn named transform teaches: since the same
# shift lands on both views, it cancels out of their relative relationship
# and only moves where the pair sits in absolute pitch space. Unlike pa_tt
# (drawn ~1/19 of the time), this trains register-invariance on every pair.
REGISTER_JITTER_MAX_SEMITONES_DEFAULT = 4

# 2026-11-03: bound on pad_whole_piece's each-side context (see
# extract_note_windows). A literal unbounded all_notes[:i]+all_notes[i+n:]
# slice is O(song length) PER WINDOW, i.e. O(song length^2) per song overall
# -- confirmed via smoke_test_pad_whole_piece.py to time out building
# windows for just 9 songs, since real training songs run 500-2000 notes
# (pop909 averages ~1500).
#
# This bound does NOT scale cleanly with node count either, though: directly
# timed on pop909 (the densest training dataset, dense simultaneous-chord
# piano texture) -- cap=10/20/30/50 each-side all built a graph in <15ms,
# but cap=100 (roughly 2x the node count of cap=50) took ~3.8 SECONDS per
# window, a ~260x jump for a 2x node increase. That's a real cliff in
# pattern_to_data/build_candidates's edge-building somewhere between ~100
# and ~200 total nodes on dense material, not smooth polynomial scaling --
# not root-caused (would need profiling build_candidates itself, not done
# here under time pressure). 50 each-side (confirmed fast on both
# bachchorales, a short/sparse dataset, and pop909, the longest/densest
# one) is used as a validated-safe operating point with real margin below
# that cliff -- NOT the largest value that happens to work, and NOT
# "whole piece" for most songs (most training-dataset songs run 500+
# notes) -- see the mentor conversation if a larger, properly-scaled
# version is wanted later (e.g. capping by graph SIZE/density rather than
# raw note count, or profiling+fixing the underlying cliff).
PAD_WHOLE_PIECE_MAX_EACH_SIDE = 30


def _offscale_fraction(pitches, key_sig):
    scale = P._build_scale(key_sig)
    if not pitches:
        return 0.0
    n_off = sum(1 for p in pitches if p % 12 not in scale)
    return n_off / len(pitches)


# ── diatonic-only mode (2026-10-25, mentor direction) ───────────────────────
# Reuses di/pa_tt (pitch_transforms.py) and the ORIGINAL off-scale gating
# design above (DI_PA_TT_MAX_OFFSCALE_FRAC/_offscale_fraction) for sp_pt/ci's
# diatonic substitutes -- see the comment above DI_PA_TT_MAX_OFFSCALE_FRAC
# for why forcibly quantizing every note is only honest on an already mostly-
# diatonic window. The newer (v27+) transforms (contour_scale/imeta_contour/
# imeta_rhythm/elaboration, the pitch jitter layer) never had this concern --
# they only touch a SUBSET of notes or rebuild new pitch content outright, so
# they're snapped to the nearest scale tone directly, not gated by off-scale
# fraction. Windows with no detected key_sig are dropped entirely at
# extraction time when diatonic_only is on (see extract_windows/
# extract_note_windows/extract_time_windows's keep_all_voices-style
# diatonic_only param) -- confirmed by direct histogram check (2026-10-26)
# that the datasets this applies to have key_signature tagged on 99-100% of
# measures (bachchorales/barbershop/pop909_official_train/urmp), ~81% for
# cmad, so this costs negligible real data rather than silently gutting it.

def _snap_to_scale(p, scale):
    """Nearest in-scale MIDI pitch to chromatic pitch p ('scale' = pitch
    classes 0-11, e.g. from P._build_scale). Ties prefer the lower pitch
    (checks -d before +d) -- an arbitrary but deterministic rule, since this
    is new code with no prior convention to match.

    CONFIRMED BUG, fixed here (2026-10-26): (p +/- d) % 12 correctly checks
    the PITCH CLASS of the shifted value (Python's modulo is always
    non-negative for a positive divisor, so this part was always right),
    but the function returned that shifted ABSOLUTE pitch unclamped -- a
    near-register-extreme note (e.g. p=0, scale missing pitch class 0 and
    11) could return p-1=-1, a pitch below valid MIDI range. Same crash
    class as elaboration/contour_scale/imeta_contour/imeta_rhythm's own
    documented register-extreme fixes (all clamp as their last step); this
    one was missed when _snap_to_scale was first written. Hit in practice:
    urmp:38 produced pitch=-1, crashing the pitch embedding lookup
    (IndexError) partway through the first real polyphonic+diatonic
    training run (job 31487971)."""
    if p % 12 in scale:
        return p
    for d in range(1, 7):
        if (p - d) % 12 in scale:
            return P.clamp_pitch(p - d)
        if (p + d) % 12 in scale:
            return P.clamp_pitch(p + d)
    return p  # unreachable -- every 12-tone scale subset has a tone within 6 semitones


def _sample_diatonic_step(seed, normal_max=4, octave_value=7, octave_prob=0.2):
    """pa_tt analogue of _sample_octave_weighted, in DIATONIC STEPS instead
    of semitones (7 steps = one octave in any 7-note scale). Same boosted-
    octave-probability design and same default normal_max (-4..4) pa_tt
    itself used before v27 removed it from the active pool."""
    rng = random.Random(seed)
    if rng.random() < octave_prob:
        return rng.choice([-octave_value, octave_value])
    return rng.choice([k for k in range(-normal_max, normal_max + 1) if k != 0])


# ── v27 (2026-08-30): harder augmentation pool ──────────────────────────────
# Replaces the diatonic transforms (di, pa_tt, key-aware pa), fragmentation
# (fr_seq/fr_single/fr_trunc_head/fr_trunc_tail), and combined transforms
# (rt_ra/ci_pa/di_pa/pa_ra_an/ra_an) with a smaller structural pool plus two
# independent post-hoc jitter LAYERS (applied in __getitem__ after the drawn
# structural transform, not drawn from TRANSFORMS itself -- see there).
# Motivation: centered-cosine invariance to the OLD pitch transforms alone
# was already ~0.88-0.97 (near ceiling) -- the augmentation task was too easy
# to add gradient signal. The new transforms target harder, annotation-
# consistent equivalences instead: URPattern annotators group contour-
# sharing occurrences with substantially different interval SIZES as the
# same motif (contour_scale/imeta_contour), and beat-strength-aware
# elaboration/contraction test "does the on-beat skeleton carry identity."
#
# NOTE on meter: this training data's JSONL schema carries no explicit time
# signature, only each measure's duration in quarter-note-beat units --
# genuinely ambiguous between simple and compound meter (a 3.0-beat bar
# could be notated 3/4 or 6/8; nothing in the schema can tell them apart).
# elaboration/contraction's compound-meter branch (dotted-quarter pulse) is
# therefore effectively unreachable on real training windows unless ts is
# explicitly threaded in as (round(bar_beats), 4) -- same simplification the
# original prototype (transform_demos/transform_demo.py) used for its real
# Essen/Bach-chorale windows, approved against those actual outputs, not
# just synthetic hand-set time signatures.
def _beat_strength(onset_in_bar, ts_num, ts_den):
    """0 = downbeat .. 4 = finest subdivision. Handles compound meter (6/8,
    9/8, 12/8 -- ts_den==8 and ts_num % 3 == 0) by finding the dotted-quarter
    pulse instead of the notated eighth-note "beat"."""
    eps = 1e-6
    beat_unit = 4.0 / ts_den                      # in quarter-beats: x/4 -> 1.0, x/8 -> 0.5
    compound = (ts_den == 8 and ts_num % 3 == 0)
    bar_len = beat_unit * ts_num
    pos = onset_in_bar % bar_len
    def near(x, m):
        return abs(x / m - round(x / m)) < eps
    if abs(pos) < eps:
        return 0
    if compound:
        group = 3 * beat_unit
        if near(pos, group):
            return 1
        if near(pos, beat_unit):
            return 2
        if near(pos, beat_unit / 2):
            return 3
        return 4
    if ts_num % 2 == 0 and near(pos, 2 * beat_unit):
        return 1                                   # mid-bar strong (beat 3 in 4/4)
    if near(pos, beat_unit):
        return 2                                   # other beats (2, 4)
    if near(pos, beat_unit / 2):
        return 3                                   # offbeat eighths
    return 4


def _resolve_ts(ts, bar_beats):
    if ts is not None:
        return ts
    if bar_beats:
        return (max(1, int(round(bar_beats))), 4)
    return (4, 4)


def _elaboration(pat, seed, ts=None, bar_beats=None, max_frac=1/3, grid=1.0/12.0,
                  diatonic_only=False, key_sig=None):
    """Insert ornaments into genuinely empty gaps between adjacent notes,
    trimming the earlier note so nothing overlaps. Only gaps whose earlier
    note starts on a strong-ish beat (strength <= 2) are eligible -- keeps
    the on-beat "skeleton" untouched, trains "strong beats carry identity."
    count +, no note-correspondence (returns a longer pattern -- excluded
    from Stage B's note loss by the generic length check in __getitem__).

    diatonic_only (2026-10-26): the inserted ornament pitch is snapped to the
    nearest scale tone instead of being left as whatever chromatic passing/
    neighbor heuristic produced it. Only the NEW note is touched, not p0/p1
    (real, already-existing notes) -- no off-scale gating needed here unlike
    sp_pt/ci's di/pa_tt substitutes, since this never retunes pre-existing
    content, only constrains newly-generated material. key_sig is assumed
    present whenever diatonic_only is True (windows lacking one are dropped
    at extraction time -- see extract_note_windows/extract_time_windows)."""
    rng = random.Random(seed)
    n, d = _resolve_ts(ts, bar_beats)
    pat = sorted(pat, key=lambda x: (x[1], x[0]))
    if len(pat) < 2:
        return None
    eps = 1e-6
    gaps = [i for i in range(len(pat) - 1)
            if _beat_strength(pat[i][1], n, d) <= 2]
    if not gaps:
        return None
    rng.shuffle(gaps)
    k = max(1, int(len(pat) * max_frac))
    out = list(pat)
    inserts = []
    for i in sorted(gaps[:k]):
        p0, r0, d0 = pat[i]
        p1, r1, d1 = pat[i + 1]
        o_dur = max(grid, min(d1 / 2, (r1 - r0) / 2))
        o_on = round((r1 - o_dur) / grid) * grid
        if o_on <= r0 + grid - eps or o_on + o_dur >= r1 + eps:
            continue                                   # no genuinely empty room
        semi = abs(p1 - p0)
        if semi in (3, 4):
            o_p = (p0 + p1) // 2
        elif semi == 2:
            o_p = p0 + (1 if p1 > p0 else -1)
        elif semi == 0:
            o_p = p0 + rng.choice([-2, -1, 1, 2])
        else:
            o_p = p0 + (2 if p1 > p0 else -2)
        o_p = P.clamp_pitch(o_p)  # p0/p1 are real valid pitches, but a note
        # sitting at/near a register extreme (p0=127, +2 -> 129) can still
        # overshoot -- same MIDI-range crash as imeta_rhythm/contour_scale.
        if diatonic_only:
            o_p = _snap_to_scale(o_p, P._build_scale(key_sig))
        out[i] = (p0, r0, o_on - r0)                    # trim earlier note
        inserts.append((o_p, o_on, o_dur))
    if not inserts:
        return None
    return sorted(out + inserts, key=lambda x: (x[1], x[0]))


def _contraction(pat, seed, ts=None, bar_beats=None, max_frac=1/4, floor=3):
    """Rest out interior notes weaker than the primary beat level (meter-
    derived: >=3 in simple meter, >=2 in compound), never below `floor`
    notes. count -, no note-correspondence."""
    rng = random.Random(seed)
    n, d = _resolve_ts(ts, bar_beats)
    pat = sorted(pat, key=lambda x: (x[1], x[0]))
    if len(pat) <= floor:
        return None
    compound = (d == 8 and n % 3 == 0)
    weak = 2 if compound else 3
    cand = [i for i in range(1, len(pat) - 1)
            if _beat_strength(pat[i][1], n, d) >= weak]
    if not cand:
        return None
    rng.shuffle(cand)
    n_drop = min(max(1, int(len(pat) * max_frac)), len(pat) - floor)
    drop = set(cand[:n_drop])
    out = [note for i, note in enumerate(pat) if i not in drop]
    if len(out) == len(pat):
        return None
    return out


def _rescale_intervals(pit, new_iv, max_range_mult, orig_span):
    """Shared reconstruction step for contour_scale/imeta_contour: rebuild a
    pitch sequence from a new interval list, re-center on the ORIGINAL mean
    (so the transform doesn't silently drift register), and signal (via
    None) when the result's range blew up past a sane multiple of the
    original span -- the caller retries with a fresh draw when that happens.

    Clamps to valid MIDI pitch [0,127] (P.clamp_pitch) as the LAST step,
    after centering -- an unclamped rescaled sequence can drift outside MIDI
    range when the original notes already sit near register extremes (e.g.
    a bass note near 0 or a high note near 127), which crashes the pitch
    embedding lookup (IndexError: index out of range) rather than failing
    gracefully. Confirmed hit in practice during v27's first local run."""
    rec = [pit[0]]
    for v in new_iv:
        rec.append(rec[-1] + v)
    shift = round(sum(pit) / len(pit) - sum(rec) / len(rec))
    rec = [p + shift for p in rec]
    if (max(rec) - min(rec)) <= max_range_mult * orig_span + 2:
        return [P.clamp_pitch(p) for p in rec]
    return None


def _contour_scale(pat, seed, lam_range=(0.6, 1.5), clamp=(1, 8), max_range_mult=1.5,
                    diatonic_only=False, key_sig=None):
    """One global interval-scale factor lambda, sign locked -- "same
    contour, uniformly bigger/smaller leaps." count/order preserved, each
    note's new pitch is still derived from ITS OWN original interval (just
    rescaled), so this keeps corr_code=1 under the generic length check.

    diatonic_only (2026-10-26): every reconstructed pitch is snapped to the
    nearest scale tone. This whole transform already rebuilds the pitch
    sequence from rescaled intervals, so snapping is an extra constraint on
    already-new content, not a retuning of untouched notes -- no off-scale
    gating needed (see _elaboration's matching note). key_sig assumed
    present whenever diatonic_only is True (see extract_note_windows/
    extract_time_windows's window-level key_sig filtering)."""
    rng = random.Random(seed)
    pat = sorted(pat, key=lambda x: (x[1], x[0]))
    pit = [p for p, _, _ in pat]
    if len(pit) < 2:
        return None
    orig_span = max(pit) - min(pit)
    iv = [b - a for a, b in zip(pit, pit[1:])]
    rec = None
    for _ in range(6):
        lam = rng.uniform(*lam_range)
        new_iv = [0 if v == 0 else
                  int(math.copysign(min(max(round(abs(v) * lam), clamp[0]), clamp[1]), v))
                  for v in iv]
        rec = _rescale_intervals(pit, new_iv, max_range_mult, orig_span)
        if rec is not None:
            break
    if rec is None:
        return None
    if diatonic_only:
        scale = P._build_scale(key_sig)
        rec = [_snap_to_scale(p, scale) for p in rec]
    return [(rec[i], pat[i][1], pat[i][2]) for i in range(len(pat))]


def _imeta_contour(pat, seed, swing=(-3, -2, -1, 1, 2, 3), clamp=(1, 10), max_range_mult=2.0,
                    diatonic_only=False, key_sig=None):
    """Per-interval magnitude resample, sign locked -- "same contour,
    intervals vary greatly" (the Courante red-motive case: occurrences share
    a +,+ contour but very different interval sizes). count/order preserved,
    corr_code=1.

    diatonic_only (2026-10-26): same scale-snapping treatment as
    _contour_scale, see its matching docstring note."""
    rng = random.Random(seed)
    pat = sorted(pat, key=lambda x: (x[1], x[0]))
    pit = [p for p, _, _ in pat]
    if len(pit) < 2:
        return None
    orig_span = max(pit) - min(pit)
    iv = [b - a for a, b in zip(pit, pit[1:])]
    rec = None
    for _ in range(6):
        new_iv = []
        for v in iv:
            if v == 0:
                new_iv.append(0)
                continue
            mag = min(max(abs(v) + rng.choice(swing), clamp[0]), clamp[1])
            new_iv.append(int(math.copysign(mag, v)))
        rec = _rescale_intervals(pit, new_iv, max_range_mult, orig_span)
        if rec is not None:
            break
    if rec is None:
        return None
    if diatonic_only:
        scale = P._build_scale(key_sig)
        rec = [_snap_to_scale(p, scale) for p in rec]
    return [(rec[i], pat[i][1], pat[i][2]) for i in range(len(pat))]


def _imeta_rhythm(pat, seed, step=(-4, -3, -2, -1, 1, 2, 3, 4), reach=14,
                   diatonic_only=False, key_sig=None):
    """Keep onsets/durations exactly, walk a brand-new pitch line from the
    first note's pitch -- for rhythm-defined motifs, where contour is NOT
    part of the identity. count/order preserved but pitches at position k>0
    are NOT derived from the anchor's original pitch there, so this is
    deliberately excluded from note-correspondence despite passing the
    generic count-preserving check (see NO_CORR_TRANSFORMS below).

    diatonic_only (2026-10-26): every walked pitch (including p0, a harmless
    no-op if it's already in scale) is snapped to the nearest scale tone --
    same "new content, no off-scale gating needed" reasoning as
    _contour_scale/_elaboration."""
    rng = random.Random(seed)
    pat = sorted(pat, key=lambda x: (x[1], x[0]))
    if len(pat) < 2:
        return None
    p0 = pat[0][0]
    rec = [p0]
    for _ in range(len(pat) - 1):
        nxt = rec[-1] + rng.choice(step)
        nxt = min(max(nxt, p0 - reach), p0 + reach)
        nxt = P.clamp_pitch(nxt)  # the reach bound is RELATIVE to p0, so if p0
        # itself sits near a register extreme (e.g. p0=120, reach=14 -> 134),
        # the relative bound alone still overshoots valid MIDI [0,127] and
        # crashes the pitch embedding lookup -- clamp absolutely too.
        rec.append(nxt)
    if diatonic_only:
        scale = P._build_scale(key_sig)
        rec = [_snap_to_scale(p, scale) for p in rec]
    return [(rec[i], pat[i][1], pat[i][2]) for i in range(len(pat))]


def _pitch_jitter_layer(pat, seed, intensity="normal", diatonic_only=False, key_sig=None):
    """+-1..2 (normal) or +-1..3 (hard) semitones (chromatic) on a random
    <=20% (normal) or <=35% (hard) of notes -- see --augment-intensity.
    Jitter LAYER: composed onto whichever structural transform's output in
    __getitem__, not drawn from TRANSFORMS itself. Replaces standalone
    pa/pa_chromatic.

    Clamps to valid MIDI [0,127] (P.clamp_pitch) -- this layer applies on
    TOP OF whatever structural transform was drawn, including ones (ci,
    sp_pt) that already clamp their OWN output internally; jittering an
    already-clamped note that landed at exactly 0 or 127 can still overshoot
    by up to 2 semitones. Same crash class as elaboration/contour_scale/
    imeta_contour/imeta_rhythm -- missed here on the first pass since this
    function isn't in TRANSFORMS itself, confirmed hit in practice under
    --chunk-bars 1 (larger windows -> more chances to land near a register
    extreme before this layer ever runs).

    diatonic_only (2026-10-26): jittered notes are snapped to the nearest
    scale tone after the chromatic jitter amount is applied -- same "new/
    altered content, no off-scale gating needed" reasoning as the other
    v27+ transforms."""
    frac, amp = (0.35, (-3, -2, -1, 1, 2, 3)) if intensity == "hard" else (0.2, (-2, -1, 1, 2))
    rng = random.Random(seed)
    idx = list(range(len(pat)))
    rng.shuffle(idx)
    hit = set(idx[:max(1, int(len(pat) * frac))])
    scale = P._build_scale(key_sig) if diatonic_only else None
    out = []
    for i, (p, r, d) in enumerate(pat):
        if i in hit:
            p = P.clamp_pitch(p + rng.choice(amp))
            if diatonic_only:
                p = _snap_to_scale(p, scale)
        out.append((p, r, d))
    return out


def _rhythm_jitter_layer(pat, seed, intensity="normal"):
    """Combined ra (delay some interior onsets by half IOI) + ra_off (halve
    some interior durations). Jitter LAYER, replaces standalone ra/ra_off.
    Neither sub-transform changes note count or reorders onsets (each only
    shifts/shrinks by less than half an inter-onset interval -- the same
    bound R.ra/R.ra_off have always enforced), so a corr_code decided before
    this layer runs stays valid afterward.

    intensity='hard' (2026-10-13): raises max_frac (fraction of interior
    notes touched) from 0.25 to 0.40 -- see rhythm_transform.ra's matching
    note on why the shift AMOUNT itself isn't touched (it's what guarantees
    no overlap), only how many notes get picked."""
    max_frac = 0.40 if intensity == "hard" else 0.25
    return R.ra_off(R.ra(pat, seed=seed, max_frac=max_frac), seed=seed + 977, max_frac=max_frac)


# Each transform takes (pat, seed, key_sig=None, ts=None). All the old
# diatonic transforms (di, pa_tt, key-aware pa) are gone, so key_sig is now
# threaded through only for backward compatibility with existing callers --
# nothing in TRANSFORMS actually reads it anymore.
def _diatonic_transpose(pat, seed, key_sig):
    """sp_pt's diatonic-only substitute: pa_tt (tonal transposition by N
    diatonic steps), gated by the ORIGINAL off-scale-fraction check (see
    DI_PA_TT_MAX_OFFSCALE_FRAC above) -- returns None (triggering
    _random_transform's existing retry-a-different-transform-instead logic)
    when the window is too chromatic for a diatonic transposition to be
    musically honest, exactly the gating the original (pre-v27) pa_tt used."""
    pitches = [p for p, r, d in pat]
    if _offscale_fraction(pitches, key_sig) > DI_PA_TT_MAX_OFFSCALE_FRAC:
        return None
    new_pitches = P.pa_tt(pitches, key_sig, n=_sample_diatonic_step(seed))
    if new_pitches is None:
        return None
    return [(new_pitches[i], pat[i][1], pat[i][2]) for i in range(len(pat))]


def _diatonic_invert(pat, key_sig):
    """ci's diatonic-only substitute: di (diatonic inversion around the
    first note, in scale-degree space). Same off-scale gating as
    _diatonic_transpose, see its docstring."""
    pitches = [p for p, r, d in pat]
    if _offscale_fraction(pitches, key_sig) > DI_PA_TT_MAX_OFFSCALE_FRAC:
        return None
    new_pitches = P.di(pitches, key_sig)
    if new_pitches is None:
        return None
    return [(new_pitches[i], pat[i][1], pat[i][2]) for i in range(len(pat))]


# 2026-10-13 --augment-intensity hard: escalated parameters for the same
# transforms, swapped in by each TRANSFORMS lambda below when intensity=
# "hard". Chosen per-transform (not a blanket multiplier) after checking
# what's actually safe to turn up -- e.g. rt_aug/rt_dim's alpha is pushed
# further (2.0->2.5, 0.5->0.4) but ra/ra_off's shift AMOUNT (half the IOI,
# in rhythm_transform.py) is deliberately NOT touched since that bound is
# what guarantees no note-overlap; only the FRACTION of notes it touches
# (0.25->0.40) is safe to raise. "normal" (default) reproduces every
# existing checkpoint's recipe exactly -- purely additive.
#
# diatonic_only=False everywhere (2026-10-26): every lambda takes it for a
# uniform call signature (_random_transform passes it unconditionally), but
# only sp_pt/ci (-> pa_tt/di, off-scale-gated) and the v27+ pitch-generating
# transforms (elaboration/contour_scale/imeta_contour/imeta_rhythm, scale-
# snapped, no gating -- see each one's own docstring) actually branch on it.
# r/rt_aug/rt_dim/contraction never touch pitch at all, identity is a no-op
# either way -- diatonic_only is accepted and ignored for API uniformity.
TRANSFORMS = {
    "identity":      lambda pat, seed, key_sig=None, ts=None, bar_beats=None, intensity="normal", diatonic_only=False: list(pat),
    "sp_pt":         lambda pat, seed, key_sig=None, ts=None, bar_beats=None, intensity="normal", diatonic_only=False: (
        _diatonic_transpose(pat, seed, key_sig) if diatonic_only else _apply_pitch(
            pat, P.sp_pt, k=_sample_octave_weighted(seed, normal_max=11, octave_value=12))),
    "ci":            lambda pat, seed, key_sig=None, ts=None, bar_beats=None, intensity="normal", diatonic_only=False: (
        _diatonic_invert(pat, key_sig) if diatonic_only else _apply_pitch(pat, P.ci)),
    "r":             lambda pat, seed, key_sig=None, ts=None, bar_beats=None, intensity="normal", diatonic_only=False: _full_retrograde(pat),
    "rt_aug":        lambda pat, seed, key_sig=None, ts=None, bar_beats=None, intensity="normal", diatonic_only=False: R.rt(
        pat, alpha=2.5 if intensity == "hard" else 2.0),
    "rt_dim":        lambda pat, seed, key_sig=None, ts=None, bar_beats=None, intensity="normal", diatonic_only=False: R.rt(
        pat, alpha=0.4 if intensity == "hard" else 0.5),
    "elaboration":   lambda pat, seed, key_sig=None, ts=None, bar_beats=None, intensity="normal", diatonic_only=False: _elaboration(
        pat, seed, ts, bar_beats, max_frac=(1 / 2 if intensity == "hard" else 1 / 3),
        diatonic_only=diatonic_only, key_sig=key_sig),
    "contraction":   lambda pat, seed, key_sig=None, ts=None, bar_beats=None, intensity="normal", diatonic_only=False: _contraction(
        pat, seed, ts, bar_beats, max_frac=(1 / 3 if intensity == "hard" else 1 / 4)),
    "contour_scale": lambda pat, seed, key_sig=None, ts=None, bar_beats=None, intensity="normal", diatonic_only=False: _contour_scale(
        pat, seed, lam_range=((0.4, 2.0) if intensity == "hard" else (0.6, 1.5)),
        diatonic_only=diatonic_only, key_sig=key_sig),
    "imeta_contour": lambda pat, seed, key_sig=None, ts=None, bar_beats=None, intensity="normal", diatonic_only=False: _imeta_contour(
        pat, seed, swing=((-5, -4, -3, -2, -1, 1, 2, 3, 4, 5) if intensity == "hard" else (-3, -2, -1, 1, 2, 3)),
        diatonic_only=diatonic_only, key_sig=key_sig),
    "imeta_rhythm":  lambda pat, seed, key_sig=None, ts=None, bar_beats=None, intensity="normal", diatonic_only=False: _imeta_rhythm(
        pat, seed,
        step=((-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6) if intensity == "hard" else (-4, -3, -2, -1, 1, 2, 3, 4)),
        reach=(20 if intensity == "hard" else 14),
        diatonic_only=diatonic_only, key_sig=key_sig),
}
TRANSFORM_NAMES = list(TRANSFORMS.keys())
# sp_pt/ci need a real key_sig when diatonic_only is on (handled by dropping
# key_sig=None windows at extraction time, not by this set -- see
# extract_note_windows/extract_time_windows's diatonic_only param). Kept
# empty, same as before: _random_transform's own key_sig-is-None pre-filter
# below is a belt-and-suspenders fallback that's unreachable in practice
# once diatonic_only windows are filtered upstream.
KEY_SIG_TRANSFORMS = set()
# Count/order-preserving transforms that must still get corr_code=0 -- the
# generic "len(pos_pat) == len(pat)" check in __getitem__ would otherwise
# wrongly grant these note-correspondence credit (see each one's docstring).
NO_CORR_TRANSFORMS = {"imeta_rhythm"}

# Hierarchical/soft-target contrastive weighting (2026-11-13): flat InfoNCE
# treats every transform's (anchor, positive) pair as equally-must-be-close,
# regardless of how semantically different that transform actually is (see
# measure_transform_similarity.py, which measures the PRETRAINED backbone's
# own mean cosine similarity per transform). TRANSFORM_CL_WEIGHT scales each
# window's contribution to the InfoNCE cross-entropy in module.py's
# _contrastive_loss -- empty dict (the default) means every transform's
# .get(tname, 1.0) returns 1.0, i.e. the exact flat-InfoNCE behavior every
# prior run used. Only populated when train_contrastive.py's
# --transform-weight-table flag loads a measured table via
# load_transform_weights() below -- opt-in, not a behavior change for any
# existing recipe/script.
TRANSFORM_CL_WEIGHT: dict = {}


def load_transform_weights(path) -> None:
    """Load a {transform_name: weight} JSON table (see
    measure_transform_similarity.py's --out) into TRANSFORM_CL_WEIGHT, in
    place, so every already-constructed Dataset instance (which only reads
    this dict per-__getitem__ call, never caches it) picks it up too."""
    with open(path) as f:
        table = json.load(f)
    unknown = [name for name in table if name not in TRANSFORMS]
    if unknown:
        raise ValueError(f"load_transform_weights: unknown transform name(s) {unknown}, "
                         f"must be from {TRANSFORM_NAMES}")
    TRANSFORM_CL_WEIGHT.clear()
    TRANSFORM_CL_WEIGHT.update(table)
    print(f"[transform weights] loaded {len(table)} from {path}: {table}")


def _transform_time_bounds(tname, full_first, full_last_end, core_lo, core_hi, intensity="normal"):
    """2026-10-13: for note_pad_mode='transform_crop' (see extract_note_windows
    and __getitem__). Every transform in the active pool preserves the FULL
    padded region's own time span either exactly or by one of two known
    rules -- confirmed directly from each transform's source, not assumed:
      - 'r' (full retrograde): reflects the whole region about ITS OWN
        [full_first, full_last_end] midpoint (see _full_retrograde) -- a
        point originally at the core's [lo, hi] maps to
        [full_first+full_last_end-hi, full_first+full_last_end-lo].
      - 'rt_aug'/'rt_dim': anchor the region's start at full_first and scale
        everything after it by a known alpha (see rhythm_transform.rt:
        new_r = r1 + alpha*(r-r1)); the core's boundary scales the same way.
        alpha MUST match whatever TRANSFORMS actually used (2.0/0.5 normal,
        2.5/0.4 hard -- see --augment-intensity) or this boundary silently
        drifts from where the real transformed notes landed.
      - everything else (identity, sp_pt, ci, contour_scale, imeta_contour,
        imeta_rhythm, elaboration, contraction, both jitter layers): timing
        is either untouched entirely (pitch-only transforms) or untouched
        at the boundary specifically (elaboration/contraction only ever
        insert/remove INTERIOR notes -- see their own docstrings) -- so the
        core's original [lo, hi] is still correct after transforming,
        regardless of intensity (intensity only changes how MANY/how FAR
        interior notes move, never whether the boundary notes do).
    Returns (new_lo, new_hi) to crop the transformed full pattern by.
    """
    if tname == "r":
        return full_first + full_last_end - core_hi, full_first + full_last_end - core_lo
    if tname == "rt_aug":
        alpha = 2.5 if intensity == "hard" else 2.0
        return full_first + alpha * (core_lo - full_first), full_first + alpha * (core_hi - full_first)
    if tname == "rt_dim":
        alpha = 0.4 if intensity == "hard" else 0.5
        return full_first + alpha * (core_lo - full_first), full_first + alpha * (core_hi - full_first)
    return core_lo, core_hi


def _apply_transform_with_padding(pat, pad_notes, key_sig, seed, counts, bar_beats,
                                   mode, return_name=False, intensity="normal",
                                   diatonic_only=False):
    """One view's (core, pad, transform_name) for __getitem__, in either
    padding mode:

    mode='real' (default, unchanged from before): only `pat` is transformed;
    `pad_notes` passes through untransformed. Also the automatic fallback
    whenever pad_notes is empty (nothing to combine), so window_unit='bars'
    and window_unit='time' are byte-identical to before regardless of mode.

    mode='transform_crop' (2026-10-13): the FULL padded region (pad_notes +
    pat, order doesn't matter -- _random_transform's own sub-transforms sort
    by onset internally) is transformed as ONE unit, then re-split into
    core/pad by TIME BOUNDARY via _transform_time_bounds, not by note
    position -- robust to count-changing transforms (elaboration/
    contraction) since they only ever touch interior notes, never the
    boundary. The padding is no longer real/untransformed -- both the new
    core and new pad come from the same transformed output, so the model
    sees the augmentation as part of one coherent musical passage instead of
    a transformed core glued to untouched context.
    """
    if not pad_notes or mode == "real":
        out = _random_transform(pat, key_sig, seed, counts=counts,
                                return_name=return_name, bar_beats=bar_beats, intensity=intensity,
                                diatonic_only=diatonic_only)
        new_core, tname = out if return_name else (out, None)
        return new_core, pad_notes, tname

    full_pat = pad_notes + pat
    core_lo = pat[0][1]
    core_hi = max(r + d for _, r, d in pat)
    full_first = min(r for _, r, _ in full_pat)
    full_last_end = max(r + d for _, r, d in full_pat)

    transformed_full, tname = _random_transform(full_pat, key_sig, seed, counts=counts,
                                                return_name=True, bar_beats=bar_beats, intensity=intensity,
                                                diatonic_only=diatonic_only)
    new_lo, new_hi = _transform_time_bounds(tname, full_first, full_last_end, core_lo, core_hi, intensity=intensity)
    new_core = [n for n in transformed_full if new_lo <= n[1] < new_hi]
    new_pad = [n for n in transformed_full if not (new_lo <= n[1] < new_hi)]
    if not new_core:
        # degenerate crop (a count-changing transform happened to empty the
        # boundary region) -- fall back to the untransformed core, same
        # safety net every _random_transform caller already relies on
        return list(pat), pad_notes, None
    return new_core, new_pad, tname


def _random_transform(pat, key_sig, seed, counts=None, return_name=False, bar_beats=None,
                       intensity="normal", diatonic_only=False):
    """Draw transforms without replacement until one succeeds. A transform
    returning None (elaboration with no eligible gap, contraction with no
    eligible weak note, etc.) no longer falls back to the raw pattern as an
    identity 'positive' -- another transform is drawn instead. Note that
    "identity" is now itself a regular pool member (an intentional, always-
    succeeding "positive = jitter only" option, see TRANSFORMS), so the
    final raw-pattern fallback below is only reachable if TRANSFORMS is ever
    edited to remove "identity" or make it fallible.

    ``counts`` (a live Counter of wins-so-far per transform name, owned by
    the calling Dataset) turns the candidate order from a flat random
    shuffle into a running-deficit priority: whichever transforms have won
    the fewest times so far are tried FIRST (ties broken by this call's own
    shuffle, so equal-count transforms don't get stuck in a fixed order).
    This matters because a flat shuffle structurally starves any transform
    with a much lower success rate than the rest (e.g. elaboration/
    contraction, which can fail on short or metrically-flat windows) --
    giving it repeated first-attempt priority whenever it's behind lets it
    claim every window it's actually capable of succeeding on, instead of
    losing almost every draw to transforms that always succeed.

    Pass ``counts=None`` (the default) to fall back to the old flat-shuffle
    behavior -- used by callers that don't track exposure (e.g. analysis
    scripts that apply every transform to every window regardless).

    ``bar_beats``: this window's bar length in quarter-note-beats (from
    ContrastiveGraphDataset.windows), used by elaboration/contraction via
    _resolve_ts to approximate a time signature as (round(bar_beats), 4) --
    see the "v27 augmentation pool" comment block above TRANSFORMS for why
    this can only ever be an approximation (the schema has no real meter).
    """
    rng = random.Random(seed)
    names = TRANSFORM_NAMES if key_sig is not None \
        else [n for n in TRANSFORM_NAMES if n not in KEY_SIG_TRANSFORMS]
    names = list(names)
    rng.shuffle(names)
    if counts is not None:
        names.sort(key=lambda n: counts.get(n, 0))
    for name in names:
        result = TRANSFORMS[name](pat, seed=seed, key_sig=key_sig, bar_beats=bar_beats, intensity=intensity,
                                   diatonic_only=diatonic_only)
        if result is not None:
            if counts is not None:
                counts[name] += 1
            return (result, name) if return_name else result
    return (pat, None) if return_name else pat


# ── window extraction ────────────────────────────────────────────────────────

def _first_full_measure(measures, threshold=0.5):
    if not measures:
        return 0
    durs    = sorted(float(m.get("dur", 4)) for m in measures)
    typical = durs[len(durs) // 2]
    if len(measures) > 1 and float(measures[0].get("dur", typical)) < typical * threshold:
        return 1
    return 0


def _measure_notes(chunk, mnum_to_measure, dataset_name, keep_all_voices=False):
    """Absolute-time (pitch, onset, dur, part) quadruples for `chunk`'s notes.

    Default (keep_all_voices=False): melody-extracted, same single voice as
    always -- `part` is carried through from whichever note extract_melody_
    notes picked (previously silently dropped here), not newly computed.

    keep_all_voices=True (2026-10-25, "keep all tracks" pipeline change, per
    mentor direction to stop reducing input to monophonic): skips melody
    extraction entirely and returns every real (non-drum) note in `chunk`
    with its own `part`, so a window can genuinely span multiple simultaneous
    voices. Only meaningful on datasets that are actually polyphonic in their
    raw form (bachchorales/barbershop/cmad/pop909_official_train/urmp,
    confirmed by sampling raw part-counts -- bimmuda/cocopops/essen/melodyhub
    are single-part even before this, so this flag is a no-op there).
    """
    if keep_all_voices:
        notes = []
        for m in chunk:
            m_start = float(m.get("start", 0))
            for n in m.get("notes", []):
                if n.get("drum", False):
                    continue
                notes.append((n["pitch"], m_start + float(n.get("start", 0)),
                              n["dur"], int(n.get("part", 0))))
        return notes

    melody = extract_melody_notes(chunk, dataset_name)
    notes = []
    for mnum, n in melody:
        m       = mnum_to_measure.get(mnum, chunk[0])
        m_start = float(m.get("start", 0))
        notes.append((n["pitch"], m_start + float(n.get("start", 0)),
                      n["dur"], int(n.get("part", 0))))
    return notes


def _gather_pad_notes(measures, mnum_to_measure, m_idx, chunk_bars,
                       core_start, core_end, pad_beats, dataset_name,
                       keep_all_voices=False):
    """Real (untransformed) (pitch, onset, dur) notes within `pad_beats` of
    the core window on each side, beat-precisely clipped to [core_start -
    pad_beats, core_end + pad_beats). Excludes anything already inside the
    core span.

    Padding's `part` field (from _measure_notes) is deliberately discarded --
    padding is context, not the window's actual motif content, and keeping
    its representation unchanged avoids touching _apply_transform_with_
    padding/to_graph's padding-handling at all. Voice-tracking (2026-10-25,
    "keep all tracks") is applied to the CORE window content only; see
    extract_note_windows/extract_time_windows's core_parts.
    """
    if pad_beats is None or pad_beats <= 0:
        return []

    lo_idx = m_idx
    while lo_idx > 0:
        prev = measures[lo_idx - 1]
        prev_end = float(prev.get("start", 0)) + float(prev.get("dur", 4))
        if prev_end <= core_start - pad_beats:
            break
        lo_idx -= 1

    hi_idx = m_idx + chunk_bars
    while hi_idx < len(measures):
        nxt = measures[hi_idx]
        if float(nxt.get("start", 0)) >= core_end + pad_beats:
            break
        hi_idx += 1

    pad_chunk = measures[lo_idx:hi_idx]
    if not pad_chunk:
        return []

    notes = []
    for pitch, onset, dur, _part in _measure_notes(pad_chunk, mnum_to_measure, dataset_name,
                                                    keep_all_voices=keep_all_voices):
        if core_start <= onset < core_end:
            continue  # already part of the core window
        if onset + dur <= core_start - pad_beats or onset >= core_end + pad_beats:
            continue  # outside the beat-precise pad boundary
        notes.append((pitch, onset, dur))
    return notes


def extract_windows(
    jsonl_path: str | Path,
    chunk_bars: int = 4,
    stride_bars: int = 4,
    max_rest_fraction: float = 0.5,
    max_rest_fraction_overall: float = 0.8,
    dataset_name: str = "",
    max_songs: int | None = None,
    pad_beats: float = 0.0,
    pad_bars: Optional[float] = None,
    keep_all_voices: bool = False,
    diatonic_only: bool = False,
) -> List[Tuple[List, List, float, str | None, str, List[int]]]:
    """Return list of (core_pattern, pad_notes, bar_beats, key_sig, song_id,
    core_parts) for all valid windows in a JSONL. `pad_notes` is empty unless
    pad_beats/pad_bars is set; when set, `pad_bars` (bar-relative, scaled by
    each song's own bar length) takes priority over the fixed `pad_beats`.
    `song_id` (e.g. "bachchorales:12") identifies which song a window came
    from, unique across datasets -- used to exclude same-song pairs from the
    negative set during contrastive training (see GraphSimCLR.training_step).

    `core_parts` (2026-10-25, "keep all tracks"): per-note voice/part tag,
    same length and ONSET-THEN-PITCH order as `core_pattern` (matching
    notes_to_pattern's own internal sort, so position i in both lists is
    always the same physical note). keep_all_voices=False (default): every
    note in `core_pattern` came from extract_melody_notes's single chosen
    voice, so this is a uniform part value, same as always. keep_all_voices=
    True: real per-note parts from the raw (non-drum) note stream, no melody
    extraction -- only meaningfully different from the default on datasets
    that are genuinely polyphonic in their raw form (see POLYPHONIC_DATASETS)."""
    windows = []
    n_songs = 0
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if max_songs is not None and n_songs >= max_songs:
                break
            song = json.loads(line)
            if dataset_name == "bimmuda" and "_full" not in song.get("name", ""):
                # BiMMuDa stores each song as several entries: numbered section
                # excerpts (_1, _2, _3, ... -- verse/chorus/etc, any count varies
                # per song) PLUS one _full entry (the complete arrangement). Using
                # both would double-count the same melodic material, since the
                # numbered sections are literally excerpted from the full song.
                continue
            measures = song.get("measures", [])
            if not measures:
                continue

            # infer bar_beats from measure durations
            durs = [float(m.get("dur", 4)) for m in measures]
            bar_beats = sorted(durs)[len(durs) // 2]
            pad = pad_bars * bar_beats if pad_bars is not None else pad_beats

            # Filtering on raw note COUNT conflates "sparse" with "few discrete note
            # onsets" -- a single sustained note filling an entire 3/4 bar (e.g. a
            # slow ballad like BiMMuDa's "Goodnight Irene") is real melodic content,
            # not an empty window, even though it's "only 1 note." Use rest/silence
            # FRACTION instead: how much of the window's total beat-duration is
            # actually covered by notes vs. left as gaps. This correctly keeps
            # long-sustained-note measures while still dropping genuinely empty ones.
            window_beats = chunk_bars * bar_beats
            start_m = _first_full_measure(measures)
            mnum_to_measure = {int(m.get("num", j)): m for j, m in enumerate(measures)}

            for m_idx in range(start_m, len(measures) - chunk_bars + 1, stride_bars):
                chunk = measures[m_idx: m_idx + chunk_bars]
                if len(chunk) < chunk_bars:
                    continue

                key_sig = next((get_key_sig(m) for m in chunk
                                if m.get("key_signature") is not None), None)
                if diatonic_only and key_sig is None:
                    continue  # no key metadata -- diatonic transforms can't apply, drop the window

                core_start = float(chunk[0].get("start", 0))
                core_end   = float(chunk[-1].get("start", 0)) + float(chunk[-1].get("dur", 4))
                notes = _measure_notes(chunk, mnum_to_measure, dataset_name,
                                        keep_all_voices=keep_all_voices)

                # PER-MEASURE rest sweep, not a single window-average check: at
                # chunk_bars>1, averaging over the whole window can hide one
                # almost-fully-silent measure sitting in the middle behind
                # mostly-full neighboring measures (e.g. 1 silent + 3 full in a
                # 4-bar window averages to 25% rest, clearing even a strict 50%
                # threshold, while that one measure is still a real near-empty
                # bar the model shouldn't see). max_rest_fraction_overall is a
                # looser secondary check on the window's total average, on top
                # of (not instead of) the per-measure floor.
                window_ok = True
                for m in chunk:
                    m_start = float(m.get("start", 0))
                    m_dur   = float(m.get("dur", bar_beats)) or bar_beats
                    m_note_dur = sum(
                        d for _, onset, d, _ in notes
                        if m_start <= onset < m_start + m_dur
                    )
                    m_rest_fraction = max(0.0, 1.0 - m_note_dur / m_dur) if m_dur > 0 else 1.0
                    if m_rest_fraction > max_rest_fraction:
                        window_ok = False
                        break
                if not window_ok:
                    continue

                total_note_dur = sum(d for _, _, d, _ in notes)
                rest_fraction = max(0.0, 1.0 - total_note_dur / window_beats) if window_beats > 0 else 1.0
                if rest_fraction > max_rest_fraction_overall:
                    continue

                # sort once, same key notes_to_pattern uses internally
                # (onset, then pitch) -- guarantees core_parts[i] names the
                # same physical note as pat[i], including stable tie-breaking
                # when two notes share an exact (onset, pitch) (e.g. a
                # doubled unison between two voices).
                notes_sorted = sorted(notes, key=lambda t: (t[1], t[0]))
                pat = R.notes_to_pattern(
                    [{"pitch": p, "start": r, "dur": d} for p, r, d, _ in notes_sorted])
                if len(pat) < 1:
                    continue
                core_parts = [part for _, _, _, part in notes_sorted]

                pad_notes = _gather_pad_notes(measures, mnum_to_measure, m_idx, chunk_bars,
                                              core_start, core_end, pad, dataset_name,
                                              keep_all_voices=keep_all_voices)

                song_id = f"{dataset_name}:{n_songs}"
                windows.append((pat, pad_notes, bar_beats, key_sig, song_id, core_parts))

            n_songs += 1

    return windows


def extract_note_windows(
    jsonl_path: str | Path,
    n_notes_choices: Tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8, 9),
    n_notes_weights: Optional[Tuple[float, ...]] = None,
    pad_fraction: float = 0.0,
    dataset_name: str = "",
    max_songs: int | None = None,
    seed: int = 0,
    keep_all_voices: bool = False,
    diatonic_only: bool = False,
    pad_whole_piece: bool = False,
    max_windows_per_song: int | None = None,
) -> List[Tuple[List, List, float, str | None, str, List[int]]]:
    """Same return shape as extract_windows (core_pattern, pad_notes,
    bar_beats, key_sig, song_id, core_parts), but a window is a run of NOTES rather than
    a fixed bar span, with a fresh size drawn from `n_notes_choices` (default:
    uniform) right before each window is cut -- v26, built because real
    annotated URPattern occurrences cluster tightly around 3-6 notes (74% of
    all 2454 occurrences fall in [3,6]), so this puts training windows on the
    same unit as both that real distribution and the 5-note eval window,
    instead of a fixed 1-bar chunk whose note count varies wildly with local
    rhythmic density -- a 34-note "1-bar" occurrence in a 16th-note passage
    isn't a longer motif than a 4-note one elsewhere, just a denser one (see
    the 2026-08-30 note-count-vs-beat-span check, r=0.567, moderate at best).

    RECALIBRATED 2026-10-13 after pulling the real full histogram (not just
    the 74%-in-[3,6] summary stat): choices widened from (3,4,5,6,7) to
    (2,3,...,9) -- 2 notes alone is 8.0% of all real occurrences (same gap
    just found and fixed on extract_time_windows's beat-based floor), and
    (3..9) covers 86.3% of real occurrences exactly vs (3..7)'s 81.0%, with
    sharply diminishing returns past 9 (each step beyond that buys <1%).
    Caveat: this is a FLAT/uniform draw over the tuple, not weighted by real
    frequency -- extending the range also means rarer large sizes (e.g. 9
    notes, 2.0% of real data) get drawn far more often in training (~12.5%)
    than they occur in reality. If (2..9) doesn't show a real improvement,
    the next step is a frequency-weighted draw instead of widening further.

    n_notes_weights (2026-10-13): optional per-choice weights (same length/
    order as n_notes_choices), passed to random.Random.choices instead of
    .choice -- lets the draw match the REAL note-count frequency (2:8.0%,
    3:16.5%, 4:25.4%, 5:12.1%, 6:20.4%, 7:6.6%, 8:3.3%, 9:2.0% of real
    URPattern occurrences) instead of uniform. None (default) = uniform,
    unchanged from before.

    pad_fraction (2026-10-13): NOTE-COUNT-based padding, not beat-based --
    pad_beats/pad_bars still aren't supported here (that mechanism is
    measure-grid-specific; see ContrastiveGraphDataset). For a window of
    actual size n, grabs floor(n * pad_fraction) real, untransformed notes
    from EACH side (immediately before/after in the same note stream) as
    pad_notes -- e.g. pad_fraction=0.5 on a 7-note window pads 3 notes each
    side. Uses the exact same (pitch, onset, dur) tuple format as
    extract_windows's _gather_pad_notes, so the existing core_mask/pooling
    machinery in pattern_graph.py/module.py needs no changes to consume it.
    0.0 (default) = no padding, unchanged from before.

    Walks each song's note sequence once; the window size is drawn fresh at
    each step via a local `random.Random(seed)` (reproducible given the same
    seed and song order), so sizes and boundaries vary ACROSS training
    windows, never WITHIN one anchor/positive pair -- both views of a given
    window are always the same underlying notes, only the transform differs
    (per the design discussion: since a positive is a transform of the SAME
    window's content, not a different window matched by true-motif label,
    there is no cross-content-contamination risk from varying size here).
    """
    rng = random.Random(seed)
    windows = []
    n_songs = 0
    min_notes = min(n_notes_choices)
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if max_songs is not None and n_songs >= max_songs:
                break
            song = json.loads(line)
            if dataset_name == "bimmuda" and "_full" not in song.get("name", ""):
                continue
            measures = song.get("measures", [])
            if not measures:
                continue

            durs = [float(m.get("dur", 4)) for m in measures]
            bar_beats = sorted(durs)[len(durs) // 2]
            mnum_to_measure = {int(m.get("num", j)): m for j, m in enumerate(measures)}
            all_notes = sorted(_measure_notes(measures, mnum_to_measure, dataset_name,
                                               keep_all_voices=keep_all_voices),
                                key=lambda t: t[1])

            i = 0
            song_windows = []
            while i < len(all_notes):
                if n_notes_weights is not None:
                    size = rng.choices(n_notes_choices, weights=n_notes_weights, k=1)[0]
                else:
                    size = rng.choice(n_notes_choices)
                chunk = all_notes[i:i + size]
                if len(chunk) < min_notes:
                    break  # tail leftover too short even for the smallest choice
                n = len(chunk)
                pad_notes = []
                if pad_whole_piece:
                    # 2026-11-03, mentor direction: pad with (up to) the WHOLE
                    # rest of the song, not a small bounded fraction/count --
                    # core_mask still marks only `chunk` as core, so pooling/
                    # loss is unaffected; this gives the backbone the piece's
                    # true neighbors for every note, same motivation as
                    # get_embeddings_whole_piece at eval time, but built INTO
                    # training instead of swapped in after the fact -- avoids
                    # the train/eval context-size mismatch that made eval-only
                    # whole-piece encoding measurably WORSE on BPS (Occ-F
                    # 0.300->0.265 on tismir, 0.301->0.249 on v28; see
                    # bps_m2bert_investigation.txt and job 31489497).
                    #
                    # NOT a literal unbounded all_notes[:i] + all_notes[i+n:]
                    # slice, though -- confirmed via direct smoke test
                    # (smoke_test_pad_whole_piece.py) that this is O(song
                    # length^2) overall per song (an O(song length) copy at
                    # EVERY window position), and real training songs run
                    # 500-2000 notes (pop909: ~1500 avg) -- that timed out
                    # building windows for just 9 songs. PAD_WHOLE_PIECE_
                    # MAX_EACH_SIDE below bounds it to a large-but-fixed
                    # neighborhood instead: still functionally "whole piece"
                    # for every song shorter than 2x that cap (the common
                    # case for bachchorales/barbershop/cmad/urmp and most of
                    # pop909), truncated only for the longest outliers, and
                    # O(cap) per window regardless of song length.
                    pad_notes = (all_notes[max(0, i - PAD_WHOLE_PIECE_MAX_EACH_SIDE):i]
                                 + all_notes[i + n:i + n + PAD_WHOLE_PIECE_MAX_EACH_SIDE])
                elif pad_fraction > 0:
                    pad_n = int(n * pad_fraction)
                    if pad_n > 0:
                        pad_notes = all_notes[max(0, i - pad_n):i] + all_notes[i + n:i + n + pad_n]
                pad_notes = [(p, r, d) for p, r, d, _ in pad_notes]  # part discarded, see _gather_pad_notes
                # sort once, same key notes_to_pattern uses internally (onset,
                # then pitch) -- guarantees core_parts[i] names the same
                # physical note as pat[i]. `chunk` itself stays onset-only-
                # sorted (unchanged) since core_start/core_end below rely on
                # chunk[0]/chunk[-1] being the window's time extremes.
                chunk_sorted = sorted(chunk, key=lambda t: (t[1], t[0]))
                pat = R.notes_to_pattern(
                    [{"pitch": p, "start": r, "dur": d} for p, r, d, _ in chunk_sorted])
                if len(pat) >= 1:
                    core_parts = [part for _, _, _, part in chunk_sorted]
                    core_start = chunk[0][1]
                    core_end = chunk[-1][1] + chunk[-1][2]
                    spanned = [m for m in measures
                               if float(m.get("start", 0)) < core_end
                               and float(m.get("start", 0)) + float(m.get("dur", bar_beats)) > core_start]
                    key_sig = next((get_key_sig(m) for m in spanned
                                    if m.get("key_signature") is not None), None)
                    if not (diatonic_only and key_sig is None):
                        song_id = f"{dataset_name}:{n_songs}"
                        song_windows.append((pat, pad_notes, bar_beats, key_sig, song_id, core_parts))
                i += size

            # 2026-11-03: cap windows per song -- without this, a long/dense
            # song (cmad averages 3525 notes, max 8282) contributes WAY more
            # training examples than a short one (essen averages 52), purely
            # from being long, not from having proportionally more distinct
            # musical content worth training on. Random subsample (not just
            # the first K) so coverage isn't biased toward the song's
            # opening. Matters most with pad_whole_piece (each window is far
            # more expensive there), but applies to any recipe.
            if max_windows_per_song is not None and len(song_windows) > max_windows_per_song:
                song_windows = rng.sample(song_windows, max_windows_per_song)
            windows.extend(song_windows)

            n_songs += 1

    return windows


# 2026-10-19: real URPattern occurrence-span histogram (2454 occurrences,
# absolute beats, <1-beat bin folded into [1,2) since min_beats=1.0 already
# excludes anything shorter) -- used by time_bin_edges/time_bin_weights to
# replace the flat uniform draw with one that matches the real distribution.
# 80.1% of real occurrences fall in [1,6) beats; a flat draw over the full
# range spends far more probability mass on 6+ beat spans than real motifs
# warrant. Widened out to 32 beats (vs the old 3-bar/~12-beat ceiling) now
# that frequency-weighting keeps that long tail appropriately rare instead
# of over-representing it the way widening a flat draw would have.
TIME_BIN_EDGES = (1, 2, 3, 4, 5, 6, 8, 12, 20, 32)
TIME_BIN_WEIGHTS = (16.8, 22.5, 22.1, 13.5, 5.7, 11.2, 5.4, 2.9, 0.04)


def extract_time_windows(
    jsonl_path: str | Path,
    min_beats: float = 1.0,
    max_bars: float = 3.0,
    min_notes: int = 2,
    max_rest_fraction: float = 0.5,
    pad_fraction: float = 0.0,
    time_bin_edges: Optional[Tuple[float, ...]] = None,
    time_bin_weights: Optional[Tuple[float, ...]] = None,
    dataset_name: str = "",
    max_songs: int | None = None,
    seed: int = 0,
    keep_all_voices: bool = False,
    diatonic_only: bool = False,
) -> List[Tuple[List, List, float, str | None, str, List[int]]]:
    """Same return shape as extract_windows/extract_note_windows, but a
    window's TARGET SPAN is drawn fresh (continuous uniform, min_beats ..
    max_bars*bar_beats) in TIME, not note count, right before each window is
    cut -- complementing extract_note_windows's note-count axis: a fixed
    time span can hold wildly different note counts depending on local
    rhythmic density, so this exercises the opposite end of the same
    "multiple window lengths" idea extract_note_windows already established
    (see the 2026-08-30 note-count-vs-beat-span check, r=0.567 -- moderate,
    not strong, meaning the two axes really are testing different things).

    Walks each song's note sequence once, same style as extract_note_windows.
    At each step: draw span_beats ~ Uniform(min_beats, max_bars*bar_beats);
    take all notes with onset in [cur_start, cur_start+span_beats). If fewer
    than min_notes notes fall in that span, extend one note at a time past
    the drawn boundary until the floor is met.

    CONFIRMED BUG, fixed here (2026-10-13): that floor extension had no cap
    -- in a sparse passage (long rests/sustained notes) it would keep
    grabbing notes however far away the next one was, producing degenerate
    "windows" up to 262 beats long on real training data (measured directly
    against the actual v28 training recipe: 40 songs/dataset, 9 datasets).
    Fixed the same way extract_windows() already handles sparse content --
    a rest-fraction check, not a hard span cap -- computed on the window's
    FINAL (possibly floor-extended) span: total note duration covered vs.
    the span's actual length. A window whose floor-extension crossed a long
    silent passage will have rest_fraction near 1.0 and gets dropped, same
    as extract_windows would drop a sparse bar. Dropped windows still
    advance `i` past their notes (no retry loop on the same sparse region).

    min_notes/max_bars widened from the original 3/2.0 (2026-10-13) after
    checking real URPattern occurrences directly: 8.0% have <3 notes, 5.9%
    span >2 bars -- the original choices were cutting off real motif shapes
    at both ends, not just an arbitrary starting guess.

    time_bin_edges/time_bin_weights (2026-10-19): replaces the flat uniform
    draw with a frequency-weighted one, matching TIME_BIN_EDGES/
    TIME_BIN_WEIGHTS (the real URPattern occurrence-span histogram) by
    default when BOTH are passed. Draws a BIN via random.Random.choices
    (weighted), then a continuous span uniformly WITHIN that bin (clamped to
    this song's own max_bars*bar_beats ceiling, so an usually small bar
    length still can't produce an absurdly long window just because a wide
    bin got picked). None/None (default) = the original flat uniform draw
    between min_beats and max_bars*bar_beats, unchanged from before.

    pad_fraction (2026-10-19): same NOTE-COUNT-based padding mechanism as
    extract_note_windows's pad_fraction (pad_beats/pad_bars still aren't
    supported here -- that mechanism is measure-grid-specific). For a
    window of actual size n (however it ended up at that size -- drawn span,
    floor-extended, doesn't matter), grabs floor(n * pad_fraction) real
    notes from EACH side in the same note stream as pad_notes. Deliberately
    reuses the note-count-proportional rule rather than a beat-proportional
    one, so a time-drawn window's padding amount means the same thing as a
    note-count-drawn window's -- both feed the exact same generic
    _apply_transform_with_padding()/_transform_time_bounds() machinery in
    __getitem__, which only ever reasons about note counts and time
    boundaries, never which extractor produced the window. 0.0 (default) =
    no padding, unchanged from before.
    """
    rng = random.Random(seed)
    windows = []
    n_songs = 0
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if max_songs is not None and n_songs >= max_songs:
                break
            song = json.loads(line)
            if dataset_name == "bimmuda" and "_full" not in song.get("name", ""):
                continue
            measures = song.get("measures", [])
            if not measures:
                continue

            durs = [float(m.get("dur", 4)) for m in measures]
            bar_beats = sorted(durs)[len(durs) // 2]
            mnum_to_measure = {int(m.get("num", j)): m for j, m in enumerate(measures)}
            all_notes = sorted(_measure_notes(measures, mnum_to_measure, dataset_name,
                                               keep_all_voices=keep_all_voices),
                                key=lambda t: t[1])

            max_beats = max_bars * bar_beats
            i = 0
            while i < len(all_notes):
                if len(all_notes) - i < min_notes:
                    break  # tail leftover too short even at the floor

                if time_bin_edges is not None and time_bin_weights is not None:
                    bin_idx = rng.choices(range(len(time_bin_weights)), weights=time_bin_weights, k=1)[0]
                    bin_lo, bin_hi = time_bin_edges[bin_idx], time_bin_edges[bin_idx + 1]
                    # clamp BOTH ends to [min_beats, max_beats] -- if the
                    # picked bin sits entirely above this song's own ceiling
                    # (small bar_beats), lo collapses to max_beats and hi
                    # follows it, giving a valid (degenerate) uniform() call
                    # instead of lo > hi.
                    lo = max(min_beats, min(bin_lo, max_beats))
                    hi = max(lo, min(bin_hi, max_beats))
                    span_beats = rng.uniform(lo, hi)
                else:
                    span_beats = rng.uniform(min_beats, max_beats)
                start_onset = all_notes[i][1]
                j = i
                while j < len(all_notes) and all_notes[j][1] < start_onset + span_beats:
                    j += 1
                while j - i < min_notes and j < len(all_notes):
                    j += 1  # enforce the floor even if the drawn span was too short
                if j - i < min_notes:
                    break  # ran out of notes before reaching the floor

                chunk = all_notes[i:j]
                actual_span = chunk[-1][1] + chunk[-1][2] - chunk[0][1]
                total_note_dur = sum(d for _, _, d, _ in chunk)
                rest_fraction = max(0.0, 1.0 - total_note_dur / actual_span) if actual_span > 0 else 1.0
                if rest_fraction > max_rest_fraction:
                    i = j  # degenerate (floor extension crossed a silent passage) -- skip, don't retry here
                    continue

                n = j - i
                pad_notes = []
                if pad_fraction > 0:
                    pad_n = int(n * pad_fraction)
                    if pad_n > 0:
                        pad_notes = all_notes[max(0, i - pad_n):i] + all_notes[j:j + pad_n]
                pad_notes = [(p, r, d) for p, r, d, _ in pad_notes]  # part discarded, see _gather_pad_notes
                # sort once, same key notes_to_pattern uses internally (onset,
                # then pitch) -- guarantees core_parts[i] names the same
                # physical note as pat[i]. `chunk` itself stays onset-only-
                # sorted (unchanged) since core_start/core_end below rely on
                # chunk[0]/chunk[-1] being the window's time extremes.
                chunk_sorted = sorted(chunk, key=lambda t: (t[1], t[0]))
                pat = R.notes_to_pattern(
                    [{"pitch": p, "start": r, "dur": d} for p, r, d, _ in chunk_sorted])
                if len(pat) >= 1:
                    core_parts = [part for _, _, _, part in chunk_sorted]
                    core_start = chunk[0][1]
                    core_end = chunk[-1][1] + chunk[-1][2]
                    spanned = [m for m in measures
                               if float(m.get("start", 0)) < core_end
                               and float(m.get("start", 0)) + float(m.get("dur", bar_beats)) > core_start]
                    key_sig = next((get_key_sig(m) for m in spanned
                                    if m.get("key_signature") is not None), None)
                    if not (diatonic_only and key_sig is None):
                        song_id = f"{dataset_name}:{n_songs}"
                        windows.append((pat, pad_notes, bar_beats, key_sig, song_id, core_parts))
                i = j

            n_songs += 1

    return windows


# ── dataset (per-window, optionally padded) ─────────────────────────────────

class ContrastiveGraphDataset(Dataset):
    def __init__(
        self,
        jsonl_paths: List[str | Path],
        chunk_bars: int = 4,
        stride_bars: int = 4,
        max_rest_fraction: float = 0.5,
        max_songs_per_dataset: int | None = None,
        seed: int = 42,
        pad_beats: float = 0.0,
        pad_bars: Optional[float] = None,
        two_view: bool = False,
        register_jitter_max_semitones: int = 0,
        window_unit: str = "bars",
        n_notes_choices: Tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8, 9),
        n_notes_weights: Optional[Tuple[float, ...]] = None,
        note_pad_fraction: float = 0.0,
        note_pad_mode: str = "real",
        time_min_beats: float = 1.0,
        time_max_bars: float = 3.0,
        time_min_notes: int = 2,
        time_max_rest_fraction: float = 0.5,
        time_bin_edges: Optional[Tuple[float, ...]] = None,
        time_bin_weights: Optional[Tuple[float, ...]] = None,
        augment_intensity: str = "normal",
        keep_all_voices: bool = False,
        diatonic_only: bool = False,
        max_songs_per_dataset_override: Optional[dict] = None,
        pad_whole_piece: bool = False,
        max_windows_per_song: Optional[int] = None,
    ):
        # window_unit="notes" (v26): windows are runs of N notes, N drawn per
        # window from n_notes_choices, instead of a fixed chunk_bars span --
        # see extract_note_windows's docstring. window_unit="time":
        # windows are a TIME span (time_min_beats .. time_max_bars*bar_beats,
        # continuous uniform), note count is whatever falls in that span
        # subject to a time_min_notes floor -- see extract_time_windows's
        # docstring for why this is a different axis from "notes", not a
        # redundant one. Both non-"bars" modes: pad_beats/pad_bars must be 0
        # (not supported -- matches every prior run's pad_beats anyway, since
        # v24/v25 both trained with pad_beats=0.0).
        if window_unit not in ("bars", "notes", "time"):
            raise ValueError(f"window_unit must be 'bars', 'notes', or 'time', got {window_unit!r}")
        if window_unit in ("notes", "time") and (pad_beats or pad_bars):
            raise ValueError(f"window_unit={window_unit!r} does not support pad_beats/pad_bars")
        if note_pad_mode not in ("real", "transform_crop"):
            raise ValueError(f"note_pad_mode must be 'real' or 'transform_crop', got {note_pad_mode!r}")
        if note_pad_mode == "transform_crop" and window_unit not in ("notes", "time"):
            raise ValueError("note_pad_mode='transform_crop' only applies to window_unit='notes' "
                             "or 'time' (note_pad_fraction, which it crops, is only produced there)")
        if pad_whole_piece and window_unit != "notes":
            raise ValueError("pad_whole_piece is only implemented for window_unit='notes' "
                             "(extract_time_windows/extract_windows have no pad_whole_piece branch yet)")
        if pad_whole_piece and note_pad_fraction > 0:
            raise ValueError("pad_whole_piece and note_pad_fraction are mutually exclusive -- "
                             "pad_whole_piece replaces the pad region with the ENTIRE rest of the "
                             "song regardless of note_pad_fraction's value, so passing both is "
                             "almost certainly not what you meant; drop one.")
        if pad_whole_piece and note_pad_mode != "real":
            raise ValueError("pad_whole_piece only makes sense with note_pad_mode='real' -- "
                             "'transform_crop' would transform the ENTIRE rest of the song as one "
                             "unit with the core then crop back to core size, which is both "
                             "pointless (defeats the point of giving the model true surrounding "
                             "context) and extremely expensive (every named transform, including "
                             "elaboration/contraction, applied to the whole piece).")
        if augment_intensity not in ("normal", "hard"):
            raise ValueError(f"augment_intensity must be 'normal' or 'hard', got {augment_intensity!r}")
        self.note_pad_mode = note_pad_mode
        self.augment_intensity = augment_intensity
        self.diatonic_only = diatonic_only
        # two_view: classic-SimCLR pairing -- BOTH views are independent random
        # transforms of the window, instead of pairing the raw original with one
        # transform. Forces invariance between arbitrary transform pairs (e.g.
        # a transposed view vs. a retrograded view) rather than always anchoring
        # on the untransformed ground truth.
        self.two_view = two_view
        self.epoch = 0
        # 0 = off (old behavior, byte-reproducible with pre-jitter runs).
        # See REGISTER_JITTER_MAX_SEMITONES above for the recommended value
        # (4) when opting in -- kept a constructor/CLI arg rather than always-on
        # so existing scripts stay reproducible unless they explicitly ask for it.
        self.register_jitter_max_semitones = register_jitter_max_semitones
        self.transform_counts: collections.Counter = collections.Counter()
        self.windows: List[Tuple[List, List, float, str | None, str, List[int]]] = []
        for ds_idx, path in enumerate(jsonl_paths):
            path = Path(path)
            if not path.exists():
                print(f"[warn] {path} not found, skipping")
                continue
            ds_name = path.stem.replace("_processed", "")
            # per-dataset override (2026-10-27): lets one dataset (e.g. pop909,
            # which has 809 songs available vs. 22-53 for the other polyphonic
            # sets) draw a different cap than the rest, instead of one global
            # number applied uniformly to every dataset in this loop.
            ds_max_songs = (max_songs_per_dataset_override or {}).get(ds_name, max_songs_per_dataset)
            if window_unit == "notes":
                # seed offset by dataset's position in jsonl_paths (NOT
                # hash(ds_name) -- Python's string hash is randomized per
                # process by default, which would silently break the
                # "reproducible given the same seed" guarantee) so different
                # datasets don't draw identical size sequences.
                wins = extract_note_windows(path, n_notes_choices=n_notes_choices,
                                            n_notes_weights=n_notes_weights,
                                            pad_fraction=note_pad_fraction,
                                            dataset_name=ds_name, max_songs=ds_max_songs,
                                            seed=seed + ds_idx, keep_all_voices=keep_all_voices,
                                            diatonic_only=diatonic_only,
                                            pad_whole_piece=pad_whole_piece,
                                            max_windows_per_song=max_windows_per_song)
            elif window_unit == "time":
                wins = extract_time_windows(path, min_beats=time_min_beats,
                                            max_bars=time_max_bars, min_notes=time_min_notes,
                                            max_rest_fraction=time_max_rest_fraction,
                                            pad_fraction=note_pad_fraction,
                                            time_bin_edges=time_bin_edges,
                                            time_bin_weights=time_bin_weights,
                                            dataset_name=ds_name, max_songs=ds_max_songs,
                                            seed=seed + ds_idx, keep_all_voices=keep_all_voices,
                                            diatonic_only=diatonic_only)
            else:
                wins = extract_windows(path, chunk_bars, stride_bars, max_rest_fraction,
                                       dataset_name=ds_name, max_songs=ds_max_songs,
                                       pad_beats=pad_beats, pad_bars=pad_bars,
                                       keep_all_voices=keep_all_voices, diatonic_only=diatonic_only)
            self.windows.extend(wins)
            print(f"  {ds_name}: {len(wins)} windows")
        print(f"[dataset] total: {len(self.windows)} windows")

        # dup_ids: windows sharing an exact transposition-agnostic pitch-interval
        # + quantized-rhythm signature get the same id (excluded from each
        # other's InfoNCE negatives the same way same-song windows already
        # are) -- catches cross-song near-duplicate phrases (e.g. nottingham's
        # stock folk-tune licks appearing in multiple songs, ~7% of its
        # windows) that _same_song_mask alone can't see. Windows with a
        # unique signature get a per-index id so they never collide.
        sig_to_ids = collections.defaultdict(list)
        self.dup_ids: List[str] = [""] * len(self.windows)
        for i, (pat, *_rest) in enumerate(self.windows):
            if len(pat) < DUP_MIN_NOTES:
                self.dup_ids[i] = f"uniq:{i}"  # too short for a meaningful signature match
            else:
                sig_to_ids[_dup_signature(pat)].append(i)
        n_dup_groups, n_dup_windows, n_cross_song_windows = 0, 0, 0
        for sig, idxs in sig_to_ids.items():
            if len(idxs) > 1:
                n_dup_groups += 1
                n_dup_windows += len(idxs)
                songs_here = {self.windows[i][4] for i in idxs}
                if len(songs_here) > 1:
                    n_cross_song_windows += len(idxs)
                for i in idxs:
                    self.dup_ids[i] = f"dup:{sig}"
            else:
                self.dup_ids[idxs[0]] = f"uniq:{idxs[0]}"
        # Most duplicate-signature groups are same-song repeats (e.g. a dance
        # tune's AABB form) -- already harmless no-ops since _same_song_mask
        # excludes those anyway. The number that matters is the cross-song
        # count: that's the new protection dup_id actually adds.
        print(f"[dedup] {n_dup_groups} duplicate-phrase groups, {n_dup_windows} windows "
              f"({n_dup_windows/len(self.windows)*100:.1f}%) share a signature with another "
              f"window ({n_cross_song_windows} windows, "
              f"{n_cross_song_windows/len(self.windows)*100:.1f}%, involve a DIFFERENT song -- "
              f"that's the count same-song exclusion alone wouldn't have caught)")

    def __len__(self):
        return len(self.windows)

    def set_epoch(self, epoch: int):
        """Re-salts the per-window transform draw + register jitter each
        epoch. Without this, __getitem__'s seeds are a fixed function of
        window index alone, so every window gets the exact same named-
        transform pairing (and, before this existed, no jitter at all) on
        every epoch for the entire run -- never resampled. Call once per
        epoch (see train_contrastive.py's epoch-start callback)."""
        self.epoch = epoch

    def __getitem__(self, idx: int):
        pat, pad_notes, bar_beats, key_sig, song_id, core_parts = self.windows[idx]
        dup_id = self.dup_ids[idx]
        epoch_salt = self.epoch * 10_000_019  # large prime, well clear of any idx*2(+1) range
        # corr_code: note-level correspondence between anchor core and positive
        # core, for the optional note-level InfoNCE (Stage B). 0 = unavailable,
        # 1 = identity (note k of the anchor maps to note k of the positive --
        # true for every count-preserving, onset-order-preserving transform in
        # the active set; both lists are onset-sorted single-voice windows),
        # 2 = reversed (full retrograde 'r': k -> n-1-k after its re-sort).
        # Count-changing transforms (elaboration, contraction) and the raw-pat
        # fallback get 0 automatically via the length check below.
        # imeta_rhythm is a DELIBERATE exception (see NO_CORR_TRANSFORMS): it
        # preserves count/order but resamples pitch independently of the
        # anchor's original pitch at each position, so granting it corr_code=1
        # would train the note-correspondence loss on unrelated pitch pairs.
        # two_view composes two unknown maps -> always 0.
        corr_code = 0
        cl_weight = 1.0  # see TRANSFORM_CL_WEIGHT -- 1.0 (flat) unless overwritten below
        if self.two_view:
            # distinct odd/even-derived seeds so the two draws are independent.
            # Both views go through note_pad_mode (if active) independently --
            # each gets its own drawn transform applied to the full padded
            # region, so anchor and positive can end up with DIFFERENT padding
            # content, unlike the standard branch below where the anchor is
            # always untransformed (and so keeps the real, untransformed pad).
            anchor_pat, anchor_pad, _ = _apply_transform_with_padding(
                pat, pad_notes, key_sig, seed=idx * 2 + epoch_salt,
                counts=self.transform_counts, bar_beats=bar_beats, mode=self.note_pad_mode,
                intensity=self.augment_intensity, diatonic_only=self.diatonic_only)
            pos_pat, pos_pad, _ = _apply_transform_with_padding(
                pat, pad_notes, key_sig, seed=idx * 2 + 1 + epoch_salt,
                counts=self.transform_counts, bar_beats=bar_beats, mode=self.note_pad_mode,
                intensity=self.augment_intensity, diatonic_only=self.diatonic_only)
            # two_view composes two independently-drawn, unknown transforms on
            # BOTH views (no corr_code tracking at all here) -- there's no
            # known index correspondence back to core_parts for either one,
            # so voice tags fall back to undifferentiated (part=0) for this
            # path, same as before 2026-10-25's "keep all tracks" change.
            anchor_parts = pos_parts = None
        else:
            anchor_pat = pat
            anchor_pad = pad_notes  # anchor itself is untransformed, so its padding stays real too
            anchor_parts = core_parts  # untransformed -- always a valid 1:1 match
            pos_pat, pos_pad, _tname = _apply_transform_with_padding(
                pat, pad_notes, key_sig, seed=idx + epoch_salt, counts=self.transform_counts,
                bar_beats=bar_beats, mode=self.note_pad_mode, return_name=True,
                intensity=self.augment_intensity, diatonic_only=self.diatonic_only)
            if _tname is not None and _tname not in NO_CORR_TRANSFORMS and len(pos_pat) == len(pat):
                corr_code = 2 if _tname == "r" else 1
            if _tname is not None:
                cl_weight = TRANSFORM_CL_WEIGHT.get(_tname, 1.0)
            # pos_parts mirrors corr_code exactly: a voice tag is only valid
            # to carry over when we KNOW the index mapping (identity or
            # reversed) a count/order-changing transform (elaboration,
            # contraction) or imeta_rhythm's deliberate pitch-resample means
            # we genuinely don't know which original voice a given output
            # note corresponds to, so it falls back to undifferentiated
            # (part=0 at to_graph time) rather than guess.
            if corr_code == 1:
                pos_parts = core_parts
            elif corr_code == 2:
                pos_parts = list(reversed(core_parts))
            else:
                pos_parts = None

            # Jitter layers (pa/ra redesign): composed onto the positive AFTER
            # the structural transform, each firing independently ~p=0.5 --
            # replaces the old standalone pa/pa_chromatic/ra/ra_off pool
            # members. Neither layer changes note count or reorders onsets
            # (see _rhythm_jitter_layer's docstring), so corr_code decided
            # above stays valid. Only applied in this (non-two_view) branch --
            # two_view's pairing semantics are already always corr_code=0, so
            # there is no correspondence guarantee to preserve there.
            jseed = idx * 7 + epoch_salt
            if random.Random(jseed + 3).random() < 0.5:
                pos_pat = _pitch_jitter_layer(pos_pat, seed=jseed + 5, intensity=self.augment_intensity,
                                              diatonic_only=self.diatonic_only, key_sig=key_sig)
            if random.Random(jseed + 11).random() < 0.5:
                pos_pat = _rhythm_jitter_layer(pos_pat, seed=jseed + 13, intensity=self.augment_intensity)

        # universal register jitter -- one shared draw per window instance,
        # applied identically to both views (see REGISTER_JITTER_MAX_SEMITONES
        # above for why this is safe to layer on top of any named transform).
        # Off (jitter_k=0, a no-op) unless register_jitter_max_semitones > 0.
        # diatonic_only draws a DIATONIC STEP count instead of a semitone
        # count (same octave-equivalent range, 7 steps/octave vs 12
        # semitones -- a fresh draw, not a conversion of a semitone value,
        # so the sampling distribution stays honest); to_graph applies it via
        # pa_tt instead of sp_pt, gated by the same off-scale check as the
        # main sp_pt->pa_tt swap (see _diatonic_transpose).
        jitter_k = 0
        if self.register_jitter_max_semitones > 0:
            m = self.register_jitter_max_semitones
            jitter_seed = idx * 100_003 + epoch_salt + 51
            if self.diatonic_only:
                m_steps = max(1, round(m * 7 / 12))
                jitter_k = random.Random(jitter_seed).choice([k for k in range(-m_steps, m_steps + 1) if k != 0])
            else:
                jitter_k = random.Random(jitter_seed).choice([k for k in range(-m, m + 1) if k != 0])

        def to_graph(core, pad, parts=None):
            combined = list(core) + list(pad)
            # parts covers only `core` (pad's voice is never tracked, see
            # _gather_pad_notes) and is only trustworthy when register jitter
            # didn't touch this graph -- _apply_pitch's effect on note
            # count/order isn't guaranteed preserved, so play it safe and
            # fall back to undifferentiated (part=0) whenever it fires.
            use_parts = parts is not None and jitter_k == 0
            if jitter_k != 0:
                if self.diatonic_only:
                    # key_sig is guaranteed non-None here (diatonic_only
                    # windows with no key signature are dropped at extraction
                    # time), but pa_tt still forcibly quantizes every note to
                    # its nearest scale degree -- same off-scale-gating
                    # concern as the main sp_pt->pa_tt swap (see
                    # _diatonic_transpose), so skip register jitter entirely
                    # on a too-chromatic window rather than distort it.
                    pitches = [p for p, _, _ in combined]
                    if _offscale_fraction(pitches, key_sig) <= DI_PA_TT_MAX_OFFSCALE_FRAC:
                        new_pitches = P.pa_tt(pitches, key_sig, n=jitter_k)
                        if new_pitches is not None:
                            combined = [(new_pitches[i], combined[i][1], combined[i][2])
                                        for i in range(len(combined))]
                else:
                    combined = _apply_pitch(combined, P.sp_pt, k=jitter_k)
            min_onset = min(r for _, r, _ in combined)
            data = pattern_to_data(
                [(pitch, r - min_onset, d) for pitch, r, d in combined],
                bar_beats=bar_beats,
                part=(list(parts) + [0] * len(pad)) if use_parts else 0,
            )
            data.core_mask = torch.tensor(
                [True] * len(core) + [False] * len(pad), dtype=torch.bool)
            return data

        a_data = to_graph(anchor_pat, anchor_pad, anchor_parts)
        p_data = to_graph(pos_pat, pos_pad, pos_parts)
        # ride along on the positive graph so Batch collates it to [B] without
        # touching contrastive_collate or any training_step signature
        p_data.corr_code = torch.tensor([corr_code], dtype=torch.long)
        p_data.cl_weight = torch.tensor([cl_weight], dtype=torch.float)
        return a_data, p_data, song_id, dup_id


def contrastive_collate(batch):
    """Collate (anchor, positive, song_id, dup_id) quadruples into two PyG
    Batch objects plus lists of song_ids and dup_ids (one per batch item,
    same order as both batches -- anchor and positive share the same
    song_id/dup_id since they're the same window). Returned as plain lists
    rather than attached to the Batch objects to avoid relying on PyG's
    non-tensor attribute collation."""
    anchors, positives, song_ids, dup_ids = zip(*batch)
    return (Batch.from_data_list(list(anchors)), Batch.from_data_list(list(positives)),
            list(song_ids), list(dup_ids))


DUP_MIN_NOTES = 4  # below this, an interval+rhythm signature is short enough
                   # to collide by pure chance across unrelated songs/datasets
                   # (e.g. a 2-note ascending step) rather than reflect a real
                   # shared phrase -- verified empirically: at chunk_bars=1,
                   # windows below this floor make up 68% of "cross-dataset
                   # duplicates" but only 24% of all windows.


def _dup_signature(pat):
    """Transposition-agnostic, rhythm-quantized signature for near-duplicate
    detection: the sequence of melodic intervals (not absolute pitches, so
    the same phrase transposed to a different key still matches) plus
    durations quantized to 16th notes. Two windows sharing this signature
    are treated as the "same phrase" for negative-exclusion purposes,
    regardless of which song or dataset they come from."""
    s = sorted(pat, key=lambda t: t[1])
    pitches = [p for p, r, d in s]
    intervals = tuple(pitches[i + 1] - pitches[i] for i in range(len(pitches) - 1))
    durs = tuple(round(d * 4) for p, r, d in s)
    return (intervals, durs)


# ── hard-negative batch sampler (offline, note-stat-based) ──────────────────

def _window_stat_vector(pat, drop_pitch_mean=False):
    """Small per-window stat vector for hard-negative batch construction --
    the surface stats the stat-correlation analysis found most strongly (and
    most consistently) encoded in the embeddings: n_notes, pitch_mean,
    note_density, dur_mean. Windows close in THIS space look alike on exactly
    the shortcuts the model currently leans on, so batching them together
    makes the in-batch negatives hard in the intended sense.

    drop_pitch_mean=True excludes pitch_mean from the grouping (n_notes/
    note_density/dur_mean only): pitch_mean similarity is also exactly the
    axis transposition/inversion/pitch-alteration positives move a window
    along, so keeping it in the hard-negative stat space sets up a direct
    tug-of-war -- the positive term pulls a transposed/inverted embedding
    toward its anchor while the hard-negative term pushes the anchor away
    from other windows sharing its pitch register, which the transformed
    positive may now resemble. See v21's submit script for the ablation this
    flag was added for."""
    import numpy as np
    pitches = np.array([p for p, _, _ in pat], dtype=float)
    onsets  = np.array(sorted(r for _, r, _ in pat), dtype=float)
    durs    = np.array([d for _, _, d in pat], dtype=float)
    n = len(pat)
    span = (onsets[-1] - onsets[0]) if n > 1 else 1.0
    if drop_pitch_mean:
        return [float(n), n / (span + 1e-9), durs.mean()]
    return [float(n), pitches.mean(), n / (span + 1e-9), durs.mean()]


class HardNegativeBatchSampler(torch.utils.data.Sampler):
    """Offline stat-based hard-negative batching: each batch is a window plus
    its nearest neighbors in note-stat space (z-scored n_notes / pitch_mean /
    note_density / dur_mean), preferring neighbors from OTHER songs (same-song
    windows are wasted slots anyway, since the same-song mask removes them
    from the negative set). The in-batch negatives InfoNCE contrasts against
    are then windows that resemble the anchor on surface stats but are real
    musical non-matches -- directly attacking the surface-stat shortcut the
    stat-correlation analysis diagnosed, instead of mostly-easy random
    negatives.

    `subset_indices`: pass Subset.indices when sampling a train split of the
    full dataset -- yielded batch indices are subset-relative, stats/song_ids
    are looked up through the mapping.

    Caveat: batches are deliberately non-uniform (stat-clustered), which also
    skews BatchNorm's per-batch statistics in the projection head; acceptable
    for a trial run but worth remembering when comparing loss curves."""

    def __init__(self, dataset, batch_size, subset_indices=None, seed=42,
                 neighbor_pool=4, drop_pitch_mean=False):
        import numpy as np
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0
        full = getattr(dataset, "dataset", dataset)  # unwrap Subset
        self.indices = list(subset_indices) if subset_indices is not None \
            else list(range(len(full)))
        self.n = len(self.indices)

        stats = np.array([_window_stat_vector(full.windows[fi][0], drop_pitch_mean=drop_pitch_mean)
                           for fi in self.indices])
        stats = (stats - stats.mean(axis=0)) / (stats.std(axis=0) + 1e-9)
        self.song_ids = [full.windows[fi][4] for fi in self.indices]

        from sklearn.neighbors import NearestNeighbors
        k = min(self.n, batch_size * neighbor_pool)
        nn = NearestNeighbors(n_neighbors=k).fit(stats)
        _, self.neighbors = nn.kneighbors(stats)   # (n, k) subset-relative rows
        print(f"[hard-neg sampler] {self.n} windows, neighbor pool k={k}")

    def __len__(self):
        return self.n // self.batch_size

    def __iter__(self):
        import numpy as np
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        order = rng.permutation(self.n)
        used = np.zeros(self.n, dtype=bool)
        fill_ptr = 0
        for seed_i in order:
            if used[seed_i]:
                continue
            batch = [seed_i]
            used[seed_i] = True
            seed_song = self.song_ids[seed_i]
            # prefer different-song stat-neighbors, then same-song ones
            for pass_same_song in (False, True):
                if len(batch) == self.batch_size:
                    break
                for nb in self.neighbors[seed_i]:
                    if len(batch) == self.batch_size:
                        break
                    if used[nb]:
                        continue
                    if (self.song_ids[nb] == seed_song) != pass_same_song:
                        continue
                    batch.append(int(nb))
                    used[nb] = True
            # top up from the shuffled leftover pool if neighbors ran out
            while len(batch) < self.batch_size and fill_ptr < self.n:
                cand = order[fill_ptr]
                fill_ptr += 1
                if not used[cand]:
                    batch.append(int(cand))
                    used[cand] = True
            if len(batch) >= 2:
                yield batch


# ── dataset (whole-piece, one encode per song per view) ─────────────────────

class WholePieceContrastiveDataset(Dataset):
    """One item per song: a real full-piece anchor pattern, a positive
    pattern where every window's core bars are independently transformed
    (leftover notes outside any window stay real, never pooled), and the
    contiguous node-index span of each window in both patterns -- so the
    backbone only has to encode each song once per view, then per-window
    embeddings are sliced out and pooled afterward, instead of re-encoding
    the whole piece once per window."""

    def __init__(
        self,
        jsonl_paths: List[str | Path],
        chunk_bars: int = 1,
        stride_bars: int | None = None,
        max_rest_fraction: float = 0.5,
        max_songs_per_dataset: int | None = None,
        seed: int = 42,
    ):
        if stride_bars is None:
            stride_bars = chunk_bars
        self.transform_counts: collections.Counter = collections.Counter()
        self.songs = []
        for path in jsonl_paths:
            path = Path(path)
            if not path.exists():
                print(f"[warn] {path} not found, skipping")
                continue
            ds_name = path.stem.replace("_processed", "")
            n = self._load(path, ds_name, chunk_bars, stride_bars,
                           max_rest_fraction, max_songs_per_dataset)
            print(f"  {ds_name}: {n} songs")
        print(f"[dataset] total: {len(self.songs)} songs, "
              f"{sum(len(s['windows']) for s in self.songs)} windows")

    def _load(self, path, ds_name, chunk_bars, stride_bars, max_rest_fraction, max_songs):
        n_seen = 0
        n_used = 0
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if max_songs is not None and n_seen >= max_songs:
                    break
                song = json.loads(line)
                n_seen += 1
                if ds_name == "bimmuda" and "_full" not in song.get("name", ""):
                    continue
                measures = song.get("measures", [])
                if not measures:
                    continue

                durs = [float(m.get("dur", 4)) for m in measures]
                bar_beats = sorted(durs)[len(durs) // 2]
                mnum_to_measure = {int(m.get("num", j)): m for j, m in enumerate(measures)}

                full_notes = sorted(_measure_notes(measures, mnum_to_measure, ds_name),
                                    key=lambda t: t[1])
                if not full_notes:
                    continue

                start_m = _first_full_measure(measures)
                window_beats = chunk_bars * bar_beats
                windows = []
                for m_idx in range(start_m, len(measures) - chunk_bars + 1, stride_bars):
                    chunk = measures[m_idx: m_idx + chunk_bars]
                    if len(chunk) < chunk_bars:
                        continue
                    core_start = float(chunk[0].get("start", 0))
                    core_end   = float(chunk[-1].get("start", 0)) + float(chunk[-1].get("dur", 4))
                    idx = [i for i, (_, r, _, _) in enumerate(full_notes) if core_start <= r < core_end]
                    if not idx or idx[-1] + 1 - idx[0] != len(idx):
                        continue  # empty, or non-contiguous (can happen with overlapping stride)

                    total_note_dur = sum(full_notes[i][2] for i in idx)
                    rest_fraction = max(0.0, 1.0 - total_note_dur / window_beats) if window_beats > 0 else 1.0
                    if rest_fraction > max_rest_fraction:
                        continue

                    key_sig = next((get_key_sig(m) for m in chunk
                                    if m.get("key_signature") is not None), None)
                    windows.append((idx[0], idx[-1] + 1, key_sig))

                if not windows:
                    continue
                self.songs.append({"notes": full_notes, "bar_beats": bar_beats, "windows": windows})
                n_used += 1
        return n_used

    def __len__(self):
        return len(self.songs)

    def __getitem__(self, idx: int):
        song = self.songs[idx]
        notes, bar_beats, windows = song["notes"], song["bar_beats"], song["windows"]

        anchor_data = self._to_data(notes, bar_beats)
        anchor_spans = [(lo, hi) for lo, hi, _ in windows]

        pos_notes: List = []
        pos_spans: List[Tuple[int, int]] = []
        prev_hi = 0
        for wi, (lo, hi, key_sig) in enumerate(windows):
            if lo > prev_hi:
                pos_notes.extend(notes[prev_hi:lo])
            sub = notes[lo:hi]
            transformed = _random_transform(sub, key_sig, seed=idx * 100003 + wi,
                                             counts=self.transform_counts)
            start = len(pos_notes)
            pos_notes.extend(transformed)
            pos_spans.append((start, len(pos_notes)))
            prev_hi = hi
        pos_notes.extend(notes[prev_hi:])
        pos_data = self._to_data(pos_notes, bar_beats)

        return {
            "anchor": anchor_data, "positive": pos_data,
            "anchor_spans": anchor_spans, "positive_spans": pos_spans,
        }

    @staticmethod
    def _to_data(notes, bar_beats):
        # notes are (pitch, onset, dur, part) since _measure_notes always
        # returns 4-tuples now (2026-10-25); this path doesn't carry part
        # through to the graph (--whole-piece isn't part of the "keep all
        # tracks" scope, nor used by any current recipe), so it's discarded
        # here, same as before this change (pattern_to_data defaults part=0).
        min_onset = min(r for _, r, _, _ in notes)
        return pattern_to_data(
            [(pitch, r - min_onset, d) for pitch, r, d, _ in notes],
            bar_beats=bar_beats,
        )


def whole_piece_collate(batch):
    """Collate whole-song items into two Batches plus window spans re-offset
    by each graph's node offset within the batch (PyG's Batch.ptr)."""
    anchors   = [b["anchor"] for b in batch]
    positives = [b["positive"] for b in batch]
    anchor_batch   = Batch.from_data_list(anchors)
    positive_batch = Batch.from_data_list(positives)

    anchor_offsets   = anchor_batch.ptr[:-1].tolist()
    positive_offsets = positive_batch.ptr[:-1].tolist()

    all_anchor_spans: List[Tuple[int, int]] = []
    all_positive_spans: List[Tuple[int, int]] = []
    for i, b in enumerate(batch):
        ao, po = anchor_offsets[i], positive_offsets[i]
        all_anchor_spans.extend((lo + ao, hi + ao) for lo, hi in b["anchor_spans"])
        all_positive_spans.extend((lo + po, hi + po) for lo, hi in b["positive_spans"])

    return anchor_batch, positive_batch, all_anchor_spans, all_positive_spans
