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

RHYTHM_CODE   = Path("/home/jhenson3/transformations/rhythm_transformations/connor_contribution/code")
PITCH_CODE    = Path("/home/jhenson3/transformations/pitch_transformations/pitch_transformations")
COMBINED_CODE = Path("/home/jhenson3/transformations/combined_transformations/code")
RAMODEL       = Path("/home/jhenson3/RAModel")
PREPROCESS    = Path("/home/jhenson3/preprocessing")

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


def _offscale_fraction(pitches, key_sig):
    scale = P._build_scale(key_sig)
    if not pitches:
        return 0.0
    n_off = sum(1 for p in pitches if p % 12 not in scale)
    return n_off / len(pitches)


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


def _elaboration(pat, seed, ts=None, bar_beats=None, max_frac=1/3, grid=1.0/12.0):
    """Insert ornaments into genuinely empty gaps between adjacent notes,
    trimming the earlier note so nothing overlaps. Only gaps whose earlier
    note starts on a strong-ish beat (strength <= 2) are eligible -- keeps
    the on-beat "skeleton" untouched, trains "strong beats carry identity."
    count +, no note-correspondence (returns a longer pattern -- excluded
    from Stage B's note loss by the generic length check in __getitem__)."""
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


def _contour_scale(pat, seed, lam_range=(0.6, 1.5), clamp=(1, 8), max_range_mult=1.5):
    """One global interval-scale factor lambda, sign locked -- "same
    contour, uniformly bigger/smaller leaps." count/order preserved, each
    note's new pitch is still derived from ITS OWN original interval (just
    rescaled), so this keeps corr_code=1 under the generic length check."""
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
    return [(rec[i], pat[i][1], pat[i][2]) for i in range(len(pat))]


def _imeta_contour(pat, seed, swing=(-3, -2, -1, 1, 2, 3), clamp=(1, 10), max_range_mult=2.0):
    """Per-interval magnitude resample, sign locked -- "same contour,
    intervals vary greatly" (the Courante red-motive case: occurrences share
    a +,+ contour but very different interval sizes). count/order preserved,
    corr_code=1."""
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
    return [(rec[i], pat[i][1], pat[i][2]) for i in range(len(pat))]


def _imeta_rhythm(pat, seed, step=(-4, -3, -2, -1, 1, 2, 3, 4), reach=14):
    """Keep onsets/durations exactly, walk a brand-new pitch line from the
    first note's pitch -- for rhythm-defined motifs, where contour is NOT
    part of the identity. count/order preserved but pitches at position k>0
    are NOT derived from the anchor's original pitch there, so this is
    deliberately excluded from note-correspondence despite passing the
    generic count-preserving check (see NO_CORR_TRANSFORMS below)."""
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
    return [(rec[i], pat[i][1], pat[i][2]) for i in range(len(pat))]


def _pitch_jitter_layer(pat, seed, frac=0.2, amp=(-2, -1, 1, 2)):
    """+-1..2 semitones (chromatic) on a random <=20% of notes. Jitter
    LAYER: composed onto whichever structural transform's output in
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
    extreme before this layer ever runs)."""
    rng = random.Random(seed)
    idx = list(range(len(pat)))
    rng.shuffle(idx)
    hit = set(idx[:max(1, int(len(pat) * frac))])
    return [(P.clamp_pitch(p + rng.choice(amp)) if i in hit else p, r, d)
            for i, (p, r, d) in enumerate(pat)]


def _rhythm_jitter_layer(pat, seed):
    """Combined ra (delay some interior onsets by half IOI) + ra_off (halve
    some interior durations). Jitter LAYER, replaces standalone ra/ra_off.
    Neither sub-transform changes note count or reorders onsets (each only
    shifts/shrinks by less than half an inter-onset interval -- the same
    bound R.ra/R.ra_off have always enforced), so a corr_code decided before
    this layer runs stays valid afterward."""
    return R.ra_off(R.ra(pat, seed=seed), seed=seed + 977)


# Each transform takes (pat, seed, key_sig=None, ts=None). All the old
# diatonic transforms (di, pa_tt, key-aware pa) are gone, so key_sig is now
# threaded through only for backward compatibility with existing callers --
# nothing in TRANSFORMS actually reads it anymore.
TRANSFORMS = {
    "identity":      lambda pat, seed, key_sig=None, ts=None, bar_beats=None: list(pat),
    "sp_pt":         lambda pat, seed, key_sig=None, ts=None, bar_beats=None: _apply_pitch(
        pat, P.sp_pt, k=_sample_octave_weighted(seed, normal_max=11, octave_value=12)),
    "ci":            lambda pat, seed, key_sig=None, ts=None, bar_beats=None: _apply_pitch(pat, P.ci),
    "r":             lambda pat, seed, key_sig=None, ts=None, bar_beats=None: _full_retrograde(pat),
    "rt_aug":        lambda pat, seed, key_sig=None, ts=None, bar_beats=None: R.rt(pat, alpha=2.0),
    "rt_dim":        lambda pat, seed, key_sig=None, ts=None, bar_beats=None: R.rt(pat, alpha=0.5),
    "elaboration":   lambda pat, seed, key_sig=None, ts=None, bar_beats=None: _elaboration(pat, seed, ts, bar_beats),
    "contraction":   lambda pat, seed, key_sig=None, ts=None, bar_beats=None: _contraction(pat, seed, ts, bar_beats),
    "contour_scale": lambda pat, seed, key_sig=None, ts=None, bar_beats=None: _contour_scale(pat, seed),
    "imeta_contour": lambda pat, seed, key_sig=None, ts=None, bar_beats=None: _imeta_contour(pat, seed),
    "imeta_rhythm":  lambda pat, seed, key_sig=None, ts=None, bar_beats=None: _imeta_rhythm(pat, seed),
}
TRANSFORM_NAMES = list(TRANSFORMS.keys())
KEY_SIG_TRANSFORMS = set()  # no diatonic transforms left (di, pa_tt, keyed pa all dropped)
# Count/order-preserving transforms that must still get corr_code=0 -- the
# generic "len(pos_pat) == len(pat)" check in __getitem__ would otherwise
# wrongly grant these note-correspondence credit (see each one's docstring).
NO_CORR_TRANSFORMS = {"imeta_rhythm"}


def _random_transform(pat, key_sig, seed, counts=None, return_name=False, bar_beats=None):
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
        result = TRANSFORMS[name](pat, seed=seed, key_sig=key_sig, bar_beats=bar_beats)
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


def _measure_notes(chunk, mnum_to_measure, dataset_name):
    """Absolute-time (pitch, onset, dur) triples for the melody notes in `chunk`."""
    melody = extract_melody_notes(chunk, dataset_name)
    notes = []
    for mnum, n in melody:
        m       = mnum_to_measure.get(mnum, chunk[0])
        m_start = float(m.get("start", 0))
        notes.append((n["pitch"], m_start + float(n.get("start", 0)), n["dur"]))
    return notes


def _gather_pad_notes(measures, mnum_to_measure, m_idx, chunk_bars,
                       core_start, core_end, pad_beats, dataset_name):
    """Real (untransformed) notes within `pad_beats` of the core window on
    each side, beat-precisely clipped to [core_start - pad_beats, core_end +
    pad_beats). Excludes anything already inside the core span."""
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
    for pitch, onset, dur in _measure_notes(pad_chunk, mnum_to_measure, dataset_name):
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
) -> List[Tuple[List, List, float, str | None, str]]:
    """Return list of (core_pattern, pad_notes, bar_beats, key_sig, song_id) for
    all valid windows in a JSONL. `pad_notes` is empty unless pad_beats/pad_bars
    is set; when set, `pad_bars` (bar-relative, scaled by each song's own bar
    length) takes priority over the fixed `pad_beats`. `song_id` (e.g.
    "bachchorales:12") identifies which song a window came from, unique across
    datasets -- used to exclude same-song pairs from the negative set during
    contrastive training (see GraphSimCLR.training_step)."""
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

                core_start = float(chunk[0].get("start", 0))
                core_end   = float(chunk[-1].get("start", 0)) + float(chunk[-1].get("dur", 4))
                notes = _measure_notes(chunk, mnum_to_measure, dataset_name)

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
                        d for _, onset, d in notes
                        if m_start <= onset < m_start + m_dur
                    )
                    m_rest_fraction = max(0.0, 1.0 - m_note_dur / m_dur) if m_dur > 0 else 1.0
                    if m_rest_fraction > max_rest_fraction:
                        window_ok = False
                        break
                if not window_ok:
                    continue

                total_note_dur = sum(d for _, _, d in notes)
                rest_fraction = max(0.0, 1.0 - total_note_dur / window_beats) if window_beats > 0 else 1.0
                if rest_fraction > max_rest_fraction_overall:
                    continue

                pat = R.notes_to_pattern(
                    [{"pitch": p, "start": r, "dur": d} for p, r, d in notes])
                if len(pat) < 1:
                    continue

                pad_notes = _gather_pad_notes(measures, mnum_to_measure, m_idx, chunk_bars,
                                              core_start, core_end, pad, dataset_name)

                song_id = f"{dataset_name}:{n_songs}"
                windows.append((pat, pad_notes, bar_beats, key_sig, song_id))

            n_songs += 1

    return windows


def extract_note_windows(
    jsonl_path: str | Path,
    n_notes_choices: Tuple[int, ...] = (3, 4, 5, 6, 7),
    dataset_name: str = "",
    max_songs: int | None = None,
    seed: int = 0,
) -> List[Tuple[List, List, float, str | None, str]]:
    """Same return shape as extract_windows (core_pattern, pad_notes,
    bar_beats, key_sig, song_id), but a window is a run of NOTES rather than
    a fixed bar span, with a fresh size drawn from `n_notes_choices` (default:
    uniform) right before each window is cut -- v26, built because real
    annotated URPattern occurrences cluster tightly around 3-6 notes (74% of
    all 2454 occurrences fall in [3,6]), so this puts training windows on the
    same unit as both that real distribution and the 5-note eval window,
    instead of a fixed 1-bar chunk whose note count varies wildly with local
    rhythmic density -- a 34-note "1-bar" occurrence in a 16th-note passage
    isn't a longer motif than a 4-note one elsewhere, just a denser one (see
    the 2026-08-30 note-count-vs-beat-span check, r=0.567, moderate at best).

    NOTE: pad_beats/pad_bars are NOT supported here -- always returns
    pad_notes=[] -- since v24/v25/v26 all train with pad_beats=0.0 (no padded
    context; see dataset.py's module docstring on why padding exists at all).
    Add real support if a future run needs padded note-windows.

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
            all_notes = sorted(_measure_notes(measures, mnum_to_measure, dataset_name),
                                key=lambda t: t[1])

            i = 0
            while i < len(all_notes):
                size = rng.choice(n_notes_choices)
                chunk = all_notes[i:i + size]
                if len(chunk) < min_notes:
                    break  # tail leftover too short even for the smallest choice
                pat = R.notes_to_pattern(
                    [{"pitch": p, "start": r, "dur": d} for p, r, d in chunk])
                if len(pat) >= 1:
                    core_start = chunk[0][1]
                    core_end = chunk[-1][1] + chunk[-1][2]
                    spanned = [m for m in measures
                               if float(m.get("start", 0)) < core_end
                               and float(m.get("start", 0)) + float(m.get("dur", bar_beats)) > core_start]
                    key_sig = next((get_key_sig(m) for m in spanned
                                    if m.get("key_signature") is not None), None)
                    song_id = f"{dataset_name}:{n_songs}"
                    windows.append((pat, [], bar_beats, key_sig, song_id))
                i += size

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
        n_notes_choices: Tuple[int, ...] = (3, 4, 5, 6, 7),
    ):
        # window_unit="notes" (v26): windows are runs of N notes, N drawn per
        # window from n_notes_choices, instead of a fixed chunk_bars span --
        # see extract_note_windows's docstring. pad_beats/pad_bars must be 0
        # in this mode (not supported -- matches every prior run's pad_beats
        # anyway, since v24/v25 both trained with pad_beats=0.0).
        if window_unit not in ("bars", "notes"):
            raise ValueError(f"window_unit must be 'bars' or 'notes', got {window_unit!r}")
        if window_unit == "notes" and (pad_beats or pad_bars):
            raise ValueError("window_unit='notes' does not support pad_beats/pad_bars")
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
        self.windows: List[Tuple[List, List, float, str | None, str]] = []
        for ds_idx, path in enumerate(jsonl_paths):
            path = Path(path)
            if not path.exists():
                print(f"[warn] {path} not found, skipping")
                continue
            ds_name = path.stem.replace("_processed", "")
            if window_unit == "notes":
                # seed offset by dataset's position in jsonl_paths (NOT
                # hash(ds_name) -- Python's string hash is randomized per
                # process by default, which would silently break the
                # "reproducible given the same seed" guarantee) so different
                # datasets don't draw identical size sequences.
                wins = extract_note_windows(path, n_notes_choices=n_notes_choices,
                                            dataset_name=ds_name, max_songs=max_songs_per_dataset,
                                            seed=seed + ds_idx)
            else:
                wins = extract_windows(path, chunk_bars, stride_bars, max_rest_fraction,
                                       dataset_name=ds_name, max_songs=max_songs_per_dataset,
                                       pad_beats=pad_beats, pad_bars=pad_bars)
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
        pat, pad_notes, bar_beats, key_sig, song_id = self.windows[idx]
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
        if self.two_view:
            # distinct odd/even-derived seeds so the two draws are independent
            anchor_pat = _random_transform(pat, key_sig, seed=idx * 2 + epoch_salt,
                                           counts=self.transform_counts, bar_beats=bar_beats)
            pos_pat    = _random_transform(pat, key_sig, seed=idx * 2 + 1 + epoch_salt,
                                           counts=self.transform_counts, bar_beats=bar_beats)
        else:
            anchor_pat = pat
            pos_pat, _tname = _random_transform(pat, key_sig, seed=idx + epoch_salt,
                                                counts=self.transform_counts, return_name=True,
                                                bar_beats=bar_beats)
            if _tname is not None and _tname not in NO_CORR_TRANSFORMS and len(pos_pat) == len(pat):
                corr_code = 2 if _tname == "r" else 1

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
                pos_pat = _pitch_jitter_layer(pos_pat, seed=jseed + 5)
            if random.Random(jseed + 11).random() < 0.5:
                pos_pat = _rhythm_jitter_layer(pos_pat, seed=jseed + 13)

        # universal register jitter -- one shared draw per window instance,
        # applied identically to both views (see REGISTER_JITTER_MAX_SEMITONES
        # above for why this is safe to layer on top of any named transform).
        # Off (jitter_k=0, a no-op) unless register_jitter_max_semitones > 0.
        jitter_k = 0
        if self.register_jitter_max_semitones > 0:
            m = self.register_jitter_max_semitones
            jitter_seed = idx * 100_003 + epoch_salt + 51
            jitter_k = random.Random(jitter_seed).choice([k for k in range(-m, m + 1) if k != 0])

        def to_graph(core):
            combined = list(core) + list(pad_notes)
            if jitter_k != 0:
                combined = _apply_pitch(combined, P.sp_pt, k=jitter_k)
            min_onset = min(r for _, r, _ in combined)
            data = pattern_to_data(
                [(pitch, r - min_onset, d) for pitch, r, d in combined],
                bar_beats=bar_beats,
            )
            data.core_mask = torch.tensor(
                [True] * len(core) + [False] * len(pad_notes), dtype=torch.bool)
            return data

        a_data, p_data = to_graph(anchor_pat), to_graph(pos_pat)
        # ride along on the positive graph so Batch collates it to [B] without
        # touching contrastive_collate or any training_step signature
        p_data.corr_code = torch.tensor([corr_code], dtype=torch.long)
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
                    idx = [i for i, (_, r, _) in enumerate(full_notes) if core_start <= r < core_end]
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
        min_onset = min(r for _, r, _ in notes)
        return pattern_to_data(
            [(pitch, r - min_onset, d) for pitch, r, d in notes],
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
