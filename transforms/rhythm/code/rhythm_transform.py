#!/usr/bin/env python3
"""Rhythm transformations for reference patterns.

Each transform is a pure, stand-alone function: one pattern in, one pattern out
(per the project's "1 input, 1 output" convention). Transforms operate on a
lightweight intermediate representation (IR):

    Note    = (pitch: int, onset: float, dur: float)   # onset/dur in beats
    Pattern = list[Note]

Definitions follow Formal_Transformation_Definitions.pdf, working in the
normalized space r_tilde_i = r_i - r_1, d_tilde_i = d_i / d_1 and converting
back to absolute beats.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

Note = Tuple[int, float, float]  # (pitch, onset, dur)
Pattern = List[Note]

# Quantization grid used throughout the dataset (see build_dataset.py: durations
# and onsets are rounded to multiples of 1/12 beat).
GRID = 1.0 / 12.0

# Split-factor weights for RA_AN, applied over whichever of {2,3,4} are valid
# for a given note (renormalized over the valid subset -- see ra_an). Notes
# shorter than SHORT_NOTE_THRESHOLD draw from SPLIT_WEIGHTS_SHORT instead,
# biased toward k=2: a short note is already closer to MIN_SPLIT_DUR, so a 3-
# or 4-way split of it disproportionately produces very short, less-useful
# sub-notes -- and in practice short notes are picked more often than long
# ones (there tend to be more of them), so left unweighted they dominate what
# RA_AN produces.
SPLIT_WEIGHTS = {2: 0.5, 3: 0.3, 4: 0.2}
SPLIT_WEIGHTS_SHORT = {2: 0.85, 3: 0.10, 4: 0.05}
SHORT_NOTE_THRESHOLD = 1.0  # beats (a quarter note)

# Shortest duration ra/ra_off/ra_an are allowed to produce. A literal 32nd
# note (0.125 beat, under the quarter-note = 1.0 beat convention used
# throughout this dataset) isn't representable on GRID at all -- 0.125 isn't
# a multiple of 1/12 -- so pinning the floor there mostly just skips notes
# instead of shortening them (e.g. every plain sixteenth note, the single
# most common duration in this dataset, since half of one is a 1.5-tick value
# with no exact grid representation). Set to GRID (1 tick, ~0.0833 beat)
# instead: the finest duration the grid -- and the pretrained PatternGraph
# checkpoint's Q_POS=Q_DUR=12 quantization, see pattern_graph.py -- can
# represent at all, so this is the most permissive floor that's still
# musically meaningful (nothing shorter is even distinguishable downstream).
MIN_SPLIT_DUR = GRID

# Notes at or below this duration are never picked at all by ra/ra_off/ra_an
# -- excluded from the candidate pool up front, not just skipped after being
# picked. Distinct from MIN_SPLIT_DUR above (a floor on the *result* of an
# alteration): this is a floor on whether a note is *eligible in the first
# place*. Set to a sixteenth note (0.25 beat): plain sixteenth notes and
# anything shorter are left alone entirely by all three transforms, since any
# alteration of them can only ever land on a triplet-flavored fragment (see
# ra_an's docstring) rather than a plausible plain subdivision.
MIN_CANDIDATE_DUR = 0.25


# ---------------------------------------------------------------------------
# Rhythm transforms
# ---------------------------------------------------------------------------

def rt(pattern: Pattern, alpha: float) -> Pattern:
    """RT - rhythmic transposition (augmentation / diminution).

    One global factor ``alpha > 0`` scales both inter-onset distances and
    durations:  r_tilde_i <- alpha * r_tilde_i,  d_tilde_i <- alpha * d_tilde_i.
    alpha > 1 augments (slower), alpha < 1 diminishes (faster).
    """
    if alpha <= 0:
        raise ValueError(f"rt requires alpha > 0, got {alpha}")
    if not pattern:
        return []
    r1 = min(r for _, r, _ in pattern)
    return [(p, r1 + alpha * (r - r1), alpha * d) for (p, r, d) in pattern]


def ra(
    pattern: Pattern,
    *,
    seed: Optional[int] = None,
    quantize: bool = True,
    grid: float = GRID,
    min_dur: float = MIN_SPLIT_DUR,
    min_candidate_dur: float = MIN_CANDIDATE_DUR,
    max_frac: float = 0.25,
) -> Pattern:
    """2026-10-13: added max_frac (default 0.25 reproduces the original fixed
    n//4 exactly, purely additive) for an optional "harder augmentation"
    caller in ~/contrastive/dataset.py (--augment-intensity hard). The shift
    AMOUNT itself (half the IOI) is intentionally not exposed -- it's what
    guarantees no overlap with the next note; only how many notes get
    touched is safe to turn up.

    RA - shift up to floor(n/4) interior notes' onsets later by half their
    IOI (at least 1 grid tick, even when floor(n/4) rounds down to 0).

    Picks interior notes i (not first, not last). IOI = onsets[i] - onsets[i-1].
    Each picked onset shifts later by IOI/2 (floored to a whole grid tick when
    ``quantize``, since half an odd tick count isn't representable on the
    grid -- see ra_an's docstring for the same issue there); written duration
    is unchanged, unless the shift would cause an overlap, in which case the
    note's own duration is trimmed to end exactly at the next note's onset
    (creating a rest) to maintain monophony. If that trim would leave a
    duration under ``min_dur`` (default: a 32nd note, same floor and same
    reasoning as ra_an/ra_off), the pick is skipped entirely and the note is
    left completely unaltered instead. All other notes unchanged.

    Each pick's prev/next onset and IOI are read from the original,
    unmodified ``pattern`` -- never from a note already shifted earlier in
    this same call -- so that whether one note gets picked is independent of
    whether its neighbor also got picked. (Previously this read the
    in-progress output array: if two adjacent notes were both picked, the
    second note's IOI was computed against the first note's already-shifted
    onset instead of its true original one, so its shift silently depended on
    -- and could compound with -- the first.)

    No two picked notes are ever adjacent: picking is a greedy random draw
    that skips any candidate next to an already-picked index, so a run of
    several neighboring notes can never all get altered in the same call
    (each pick still only ever touches itself, as above -- this just keeps
    alterations from landing right next to each other and reading as one
    dense, tangled cluster).

    Notes at or below ``min_candidate_dur`` (default: a sixteenth note) are
    excluded from the candidate pool entirely -- never picked at all, not
    even considered -- since shifting them can only ever land on a
    triplet-flavored fragment rather than a plausible plain subdivision (see
    ra_an's docstring for why).

    When ``quantize``, the input is snapped to the grid first (via
    ``quantize_pattern``) before anything else happens. Every clamp/trim
    decision below compares *rounded* tick positions (a note's own rounded
    onset against its rounded neighbors), which is only trustworthy if all
    onsets were rounded consistently to begin with -- fed ungridded input
    directly, two notes can independently round in a way that overlaps even
    though the original floats didn't (this bit rt_ra in combined_transforms
    before ra/ra_an quantized their own input; ra_off never had the problem
    since it only ever compares a note's duration to itself, never to a
    neighbor's position).
    """
    if not pattern:
        return []
    pat = quantize_pattern(pattern, grid=grid) if quantize else sorted(pattern, key=lambda note: (note[1], note[0]))
    n = len(pat)
    if n < 3:
        return list(pat)
    rng = random.Random(seed)

    n_alter = max(1, int(n * max_frac))
    candidates = [i for i in range(1, n - 1) if pat[i][2] > min_candidate_dur]
    rng.shuffle(candidates)
    to_alter: List[int] = []
    picked = set()
    for idx in candidates:
        if idx - 1 in picked or idx + 1 in picked:
            continue
        to_alter.append(idx)
        picked.add(idx)
        if len(to_alter) == n_alter:
            break
    to_alter.sort()

    out = list(pat)
    for i in to_alter:
        p, r, d = pat[i]
        prev_onset = pat[i - 1][1]
        next_onset = pat[i + 1][1]

        if quantize:
            r_ticks = round(r / grid)
            prev_ticks = round(prev_onset / grid)
            next_ticks = round(next_onset / grid)
            shift_ticks = max((r_ticks - prev_ticks) // 2, 1)
            nr_ticks = r_ticks + shift_ticks
            if nr_ticks >= next_ticks:
                continue  # no room to shift later; leave unchanged
            d_ticks = min(round(d / grid), next_ticks - nr_ticks)
            new_dur = d_ticks * grid
            if new_dur < min_dur - 1e-9:
                continue  # would trim below the floor; leave unaltered
            out[i] = (p, nr_ticks * grid, new_dur)
        else:
            delta = (r - prev_onset) * 0.5
            nr = r + delta
            if nr >= next_onset:
                continue
            new_dur = min(d, next_onset - nr)
            if new_dur < min_dur:
                continue
            out[i] = (p, nr, new_dur)

    return out


def ra_off(
    pattern: Pattern,
    *,
    seed: Optional[int] = None,
    quantize: bool = True,
    grid: float = GRID,
    min_dur: float = MIN_SPLIT_DUR,
    min_candidate_dur: float = MIN_CANDIDATE_DUR,
    max_frac: float = 0.25,
) -> Pattern:
    """2026-10-13: added max_frac (default 0.25 reproduces the original fixed
    n//4 exactly, purely additive) -- see ra's matching docstring note.

    RA_OFF - RA "offset": shorten up to floor(n/4) interior notes'
    durations by half (floored to a whole grid tick, at least 1 tick) instead
    of shifting their onsets. Mirrors ``ra`` exactly but alters the note's
    *offset* (release point) instead of its onset -- onsets are never
    touched, so unlike ``ra`` there's no overlap risk and nothing else ever
    needs trimming; shortening a note only ever opens a rest after it.

    Picks interior notes i (not first, not last; same convention as ``ra``,
    though offset changes don't actually require a neighbor to be well
    defined -- kept for consistency), with no two picks adjacent (same rule
    and same reasoning as ``ra``: prevents several neighboring notes all
    getting shortened at once and reading as one dense, choppy cluster).
    Notes at or below ``min_candidate_dur`` (default: a sixteenth note) are
    excluded from the candidate pool entirely, same reasoning as ``ra``.

    A note whose halved duration would fall under ``min_dur`` (default: a
    32nd note) is left unaltered rather than shortened below it. All other
    notes -- onsets, and any note not picked -- are completely unchanged.

    When ``quantize``, the input is snapped to the grid first (via
    ``quantize_pattern``), same as ``ra``. Not strictly required for
    correctness here specifically -- unlike ``ra``, a duration decision never
    compares against a neighbor's position, only a note's own original
    duration, so ra_off can't produce an overlap regardless of whether the
    input was already grid-aligned -- but this keeps its output consistently
    grid-aligned too, matching ra/ra_an, rather than silently passing through
    whatever onset precision the input happened to have.
    """
    if not pattern:
        return []
    pat = quantize_pattern(pattern, grid=grid) if quantize else sorted(pattern, key=lambda note: (note[1], note[0]))
    n = len(pat)
    if n < 3:
        return list(pat)
    rng = random.Random(seed)

    n_alter = max(1, int(n * max_frac))
    candidates = [i for i in range(1, n - 1) if pat[i][2] > min_candidate_dur]
    rng.shuffle(candidates)
    to_alter: List[int] = []
    picked = set()
    for idx in candidates:
        if idx - 1 in picked or idx + 1 in picked:
            continue
        to_alter.append(idx)
        picked.add(idx)
        if len(to_alter) == n_alter:
            break
    to_alter.sort()

    out = list(pat)
    for i in to_alter:
        p, r, d = pat[i]

        if quantize:
            d_ticks = round(d / grid)
            new_d_ticks = max(d_ticks // 2, 1)
            new_d = new_d_ticks * grid
            if new_d < min_dur - 1e-9:
                continue  # would fall below the floor; leave unaltered
            out[i] = (p, r, new_d)
        else:
            new_d = d * 0.5
            if new_d < min_dur:
                continue
            out[i] = (p, r, new_d)

    return out


def ra_an(
    pattern: Pattern,
    *,
    seed: Optional[int] = None,
    quantize: bool = True,
    grid: float = GRID,
    min_split_dur: float = MIN_SPLIT_DUR,
    min_candidate_dur: float = MIN_CANDIDATE_DUR,
    allowed_k: Sequence[int] = (2, 3, 4),
) -> Pattern:
    """RA_AN - RA "added notes": subdivide up to floor(n/4) notes (at least 1)
    into k in ``allowed_k`` (default {2, 3, 4}) same-pitch notes instead of
    shifting their onsets.

    Note-selection mirrors ``ra`` (randomly pick ~25% of notes, at least one).
    For each picked note (pitch p, onset r, duration d), k is drawn from
    whichever of ``allowed_k`` divide the note's duration into a *whole*
    number of grid ticks (so every sub-note comes out exactly equal, with no
    rounding), weighted by ``SPLIT_WEIGHTS`` (2:0.5, 3:0.3, 4:0.2) for notes
    >= ``SHORT_NOTE_THRESHOLD`` (a quarter note) or ``SPLIT_WEIGHTS_SHORT``
    (2:0.85, 3:0.10, 4:0.05) for shorter notes -- renormalized over just the
    valid subset (e.g. a note where only {2,3} are valid and default weights
    apply draws 2 with probability 0.5/0.8); the note is then replaced by
    k such notes at pitch p spanning
    [r, r+d). A note with no such k (including any k whose equal share would
    fall under ``min_split_dur``) is left unaltered. All other notes are
    unchanged. Pitch alteration (RA_AN + PA) is left for later.

    Only k=2 ever produces a plain duple subdivision (an eighth splits into
    two sixteenths, etc.) regardless of the note's own metric context; k=3
    and k=4 introduce a triplet grouping (e.g. a sixteenth note only
    divides evenly by 3, giving three 32nd-note triplets), which can read as
    an oddly nested tuplet against an otherwise straight passage. Pass
    ``allowed_k=(2,)`` to only ever produce plain duple splits.

    Why divisibility instead of "split then round each edge": the pretrained
    PatternGraph checkpoint quantizes onset/duration to 1/12-beat ticks
    (Q_POS=Q_DUR=12, see pattern_graph.py), so e.g. a plain 32nd note (1.5
    ticks) isn't representable downstream at all. Splitting a sixteenth note
    (3 ticks) in half used to quantize each edge independently, landing on a
    1-tick + 2-tick pair instead of two equal 32nds -- because two equal 32nds
    don't exist on this grid. Requiring the split to land on whole ticks up
    front avoids proposing splits the grid can't represent evenly in the
    first place, so every sub-note this returns is both equal-length and
    exactly grid-aligned.

    When ``quantize`` (default), the input no longer needs to already be
    grid-aligned -- it's snapped first via ``quantize_pattern``, same as
    ``ra``/``ra_off``, so a source note's start/end used to build the split
    always agree with how its neighbors got rounded too. Fed ungridded
    input directly without this, splitting one note and independently
    rounding the next note's untouched onset can disagree enough to overlap
    (this is what broke rt_ra in combined_transforms before ra_an quantized
    its own input).

    Notes at or below ``min_candidate_dur`` (default: a sixteenth note) are
    excluded from the candidate pool entirely -- never picked at all -- since
    any split of them can only ever land on a triplet-flavored fragment (see
    above), not a plausible plain subdivision.

    No two picked notes are ever adjacent (same rule and reasoning as ``ra``):
    several neighboring notes all getting split in the same call packs many
    unevenly-sized fragments into a short span, which can read as an ugly,
    hard-to-notate grouping even though each individual split is clean and
    grid-exact on its own.
    """
    if not pattern:
        return []
    pat = quantize_pattern(pattern, grid=grid) if quantize else sorted(pattern, key=lambda note: (note[1], note[0]))
    n = len(pat)
    rng = random.Random(seed)

    n_alter = max(1, n // 4)
    candidates = [i for i in range(n) if pat[i][2] > min_candidate_dur]
    rng.shuffle(candidates)
    to_alter_list: List[int] = []
    picked = set()
    for idx in candidates:
        if idx - 1 in picked or idx + 1 in picked:
            continue
        to_alter_list.append(idx)
        picked.add(idx)
        if len(to_alter_list) == n_alter:
            break
    to_alter = set(to_alter_list)

    out: Pattern = []
    for i, (p, r, d) in enumerate(pat):
        if i not in to_alter:
            out.append((p, r, d))
            continue

        weights = SPLIT_WEIGHTS_SHORT if d < SHORT_NOTE_THRESHOLD else SPLIT_WEIGHTS

        if quantize:
            r_units = round(r / grid)
            d_units = round(d / grid)
            min_units = min_split_dur / grid
            valid_k = [
                k for k in allowed_k
                if d_units % k == 0 and d_units // k >= min_units - 1e-9
            ]
            if not valid_k:
                out.append((p, r, d))  # no whole-tick equal split available
                continue
            k = rng.choices(valid_k, weights=[weights[kk] for kk in valid_k])[0]
            sub_units = d_units // k
            out.extend(
                (p, (r_units + j * sub_units) * grid, sub_units * grid)
                for j in range(k)
            )
        else:
            valid_k = [k for k in allowed_k if d / k >= min_split_dur]
            if not valid_k:
                out.append((p, r, d))
                continue
            k = rng.choices(valid_k, weights=[weights[kk] for kk in valid_k])[0]
            sub_dur = d / k
            out.extend((p, r + j * sub_dur, sub_dur) for j in range(k))

    return out


# ---------------------------------------------------------------------------
# Pattern utilities
# ---------------------------------------------------------------------------

def quantize_pattern(pattern: Pattern, grid: float = GRID) -> Pattern:
    """Snap onsets and durations to ``grid`` (durations clamped to >= grid).

    Two-pass, monotonic by construction so quantization itself can never
    introduce an overlap or duplicate onset:

    1. Quantize onsets independently, but force each one strictly after the
       previous (by at least one grid tick) if rounding would otherwise land
       it at or before the previous note's quantized onset.
    2. Quantize each duration, then trim (never extend) it to stop at the
       next note's quantized onset if naive rounding would overlap it.

    Naively rounding onset and duration fully independently, with no such
    coupling, can overlap two notes that were originally touching or merely
    close -- e.g. r=0.6 tick, d=0.6 tick (touching a note at r+d=1.2 ticks):
    r and d each round to 1 tick independently (giving an end at 2 ticks),
    while the next note's onset (1.2 ticks) also rounds to 1 tick -- a
    1-tick overlap that doesn't exist in the unquantized input.
    """
    if not pattern:
        return []
    pat = sorted(pattern, key=lambda note: (note[1], note[0]))
    n = len(pat)

    r_q = []
    prev = None
    for (_, r, _) in pat:
        rr = round(r / grid) * grid
        if prev is not None and rr <= prev + 1e-9:
            rr = prev + grid
        r_q.append(rr)
        prev = rr

    out = []
    for i, (p, r, d) in enumerate(pat):
        d_q = max(round(d / grid), 1) * grid
        if i + 1 < n:
            d_q = min(d_q, r_q[i + 1] - r_q[i])
        out.append((p, r_q[i], d_q))
    return out


def notes_to_pattern(notes: Sequence[dict]) -> Pattern:
    """Convert a list of JSONL note dicts (start/dur/pitch) to a Pattern.

    Notes are sorted by (onset, pitch) so the pattern is a proper time-ordered
    sequence (raw measure notes are not guaranteed to be onset-sorted)."""
    pattern = [
        (int(n["pitch"]), float(n["start"]), float(n["dur"])) for n in notes
    ]
    pattern.sort(key=lambda note: (note[1], note[0]))
    return pattern


def pattern_to_notes(
    pattern: Pattern, template: Optional[Sequence[dict]] = None
) -> List[dict]:
    """Convert a Pattern back to JSONL-style note dicts.

    If ``template`` is given, extra fields (part, drum, midi_idx) are carried
    over note-by-note; otherwise sensible defaults are used.
    """
    out = []
    for i, (p, r, d) in enumerate(pattern):
        base = dict(template[i]) if template and i < len(template) else {}
        base.update(
            {
                "start": round(r, 6),
                "dur": round(d, 6),
                "pitch": int(p),
                "part": base.get("part", 0),
                "drum": base.get("drum", False),
            }
        )
        out.append(base)
    return out


def load_pattern_from_jsonl(
    path, song_index: int = 0, measure_index: int = 0
) -> Pattern:
    """Pull one measure's notes from a compiled <dataset>_processed.jsonl as a
    Pattern (a convenience stand-in for a real annotated reference pattern)."""
    path = Path(path)
    with path.open() as f:
        for i, line in enumerate(f):
            if i == song_index:
                song = json.loads(line)
                notes = song["measures"][measure_index]["notes"]
                return notes_to_pattern(notes)
    raise IndexError(f"song_index {song_index} out of range for {path}")


# ---------------------------------------------------------------------------
# MIDI rendering (so transformations can be listened to)
# ---------------------------------------------------------------------------

def pattern_to_midi(pattern: Pattern, out_path, tempo: int = 120, program: int = 0,
                    anchor_zero: bool = True, time_sig: str = "4/4"):
    """Render a Pattern to a single-track MIDI file using miditoolkit.

    With ``anchor_zero`` (default) the earliest onset is shifted to 0, which keeps
    internal timing intact and tolerates patterns with negative measure-relative
    starts. Pass ``anchor_zero=False`` to preserve absolute onsets so a leading
    rest (e.g. a fragment that starts partway through its window) stays audible.

    ``time_sig`` should be a string like "4/4" or "3/4".
    """
    import miditoolkit

    tpb = 480
    midi = miditoolkit.MidiFile(ticks_per_beat=tpb)
    midi.tempo_changes = [miditoolkit.TempoChange(tempo, 0)]
    try:
        num_str, den_str = time_sig.split("/")
        midi.time_signature_changes = [
            miditoolkit.TimeSignature(numerator=int(num_str), denominator=int(den_str), time=0)
        ]
    except Exception:
        pass  # leave miditoolkit default (4/4)
    inst = miditoolkit.Instrument(program=program, is_drum=False, name="pattern")
    base = min((r for _, r, _ in pattern), default=0.0) if anchor_zero else 0.0
    sorted_pat = sorted(pattern, key=lambda n: (n[1], n[0]))
    tick_starts = [max(int(round((r - base) * tpb)), 0) for _, r, _ in sorted_pat]
    for idx, (p, r, d) in enumerate(sorted_pat):
        start = tick_starts[idx]
        end   = int(round(((r - base) + d) * tpb))
        if idx + 1 < len(sorted_pat):
            end = min(end, tick_starts[idx + 1])
        inst.notes.append(
            miditoolkit.Note(velocity=80, pitch=int(p), start=start, end=max(end, start + 1))
        )
    midi.instruments = [inst]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    midi.dump(str(out_path))
    return out_path


# ---------------------------------------------------------------------------
# torch_geometric.data.Data seam (deferred until the PatternGraph checkpoint
# defines the node-feature schema). Implement these two once known; the
# transforms above stay unchanged.
# ---------------------------------------------------------------------------

def from_data(data) -> Pattern:  # pragma: no cover - pending checkpoint schema
    raise NotImplementedError(
        "Pending PatternGraph checkpoint: map data.x columns -> (pitch, onset, dur)."
    )


def to_data(pattern: Pattern, template):  # pragma: no cover - pending schema
    raise NotImplementedError(
        "Pending PatternGraph checkpoint: write (pitch, onset, dur) back into a "
        "cloned Data, preserving edge_index / edge_attr."
    )


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def _fmt(pattern: Pattern) -> str:
    return "[" + ", ".join(f"(p{p},r{r:g},d{d:g})" for (p, r, d) in pattern) + "]"


if __name__ == "__main__":
    BASE = Path(__file__).resolve().parent.parent
    jsonl = BASE / "compiled_jsonl" / "cocopops_processed.jsonl"

    # Pick a measure with a few notes to make the effect visible.
    ref = load_pattern_from_jsonl(jsonl, song_index=0, measure_index=3)
    print("REF    ", _fmt(ref))
    print("RT a=2 ", _fmt(rt(ref, alpha=2.0)), "  (augmentation)")
    print("RT a=.5", _fmt(rt(ref, alpha=0.5)), "  (diminution)")
    print("RA     ", _fmt(ra(ref, seed=0)))
    print("RA_AN  ", _fmt(ra_an(ref, seed=0)))

    # Sanity checks of the formal constraints.
    assert all(
        abs(rt(ref, 2.0)[i][2] - 2.0 * ref[i][2]) < 1e-9 for i in range(len(ref))
    ), "RT must scale durations by alpha"
    assert len(ra(ref, seed=0)) == len(ref), "RA must preserve note count"
    an = ra_an(ref, seed=0)
    assert len(an) >= len(ref), "RA_AN must not remove notes"
    assert all(d >= MIN_SPLIT_DUR - GRID for (_, _, d) in an), (
        "RA_AN sub-notes must not fall meaningfully below the 32nd-note floor"
    )
    print("\nAll rhythm-transform invariants hold.")
