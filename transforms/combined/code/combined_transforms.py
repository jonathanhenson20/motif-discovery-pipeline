#!/usr/bin/env python3
"""Combined transforms: compositions of a rhythm transform and a pitch
transform, where the pitch transform is deliberately scoped to only the
notes the rhythm transform touched (rather than an independent random 25%
of the whole pattern, which is what you'd get by just chaining pa(ra_an(x))
blindly).

Reuses rhythm_transform.py (rhythm_transformations/connor_contribution/code)
and pitch_transforms.py + generate_bar_snippets.py (pitch_transformations/
pitch_transformations) unmodified via sys.path -- none of those files are
touched by this module.
"""

from __future__ import annotations
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()

import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

_RHYTHM_CODE_DIR = Path(_P.RHYTHM_CODE)
_PITCH_CODE_DIR = Path(_P.PITCH_CODE)
for _p in (_RHYTHM_CODE_DIR, _PITCH_CODE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import rhythm_transform as R  # noqa: E402
from pitch_transforms import pa, invert, di, _build_scale, clamp_pitch  # noqa: E402
from generate_bar_snippets import get_key_sig  # noqa: E402

Note = R.Note
Pattern = R.Pattern


def _group_by_source_note(original: Pattern, expanded: Pattern) -> List[List[int]]:
    """Map each note in ``original`` to the list of ``expanded`` indices it
    became. ``expanded`` must be ra_an's output for ``original`` -- i.e. same
    total duration per source note, sub-notes in onset order immediately
    following one another. A source note that wasn't split maps to a
    single-index list.

    ``expanded`` can come up short of ``original``'s total duration --
    quantization can occasionally merge or drop a sub-note -- in which case
    remaining source notes get an empty group rather than indexing past the
    end; callers should treat an empty group as "unsplit, nothing to alter"
    the same as a single-index group.
    """
    groups: List[List[int]] = []
    j = 0
    for (_, _, d) in original:
        if j >= len(expanded):
            groups.append([])
            continue
        group = [j]
        total = expanded[j][2]
        j += 1
        while total < d - 1e-6 and j < len(expanded):
            group.append(j)
            total += expanded[j][2]
            j += 1
        groups.append(group)
    return groups


def pa_ra_an(
    pattern: Pattern,
    *,
    seed: Optional[int] = None,
    quantize: bool = True,
    grid: float = R.GRID,
    min_split_dur: float = R.MIN_SPLIT_DUR,
    ra_an_allowed_k: List[int] = (2,),
    pa_max_deviation: int = 2,
    pa_p_diatonic: float = 0.7,
    pa_alter_prob: float = 1.0,
    key_signature: Optional[int] = None,
) -> Pattern:
    """PA + RA_AN: apply ra_an's rhythmic subdivision, then apply PA's pitch
    alteration to the notes ra_an actually added (every sub-note of every
    split note) -- not to an independent random subset of the whole output.
    Notes ra_an left untouched keep their original pitch untouched too,
    always.

    ``ra_an_allowed_k`` defaults to ``(2,)`` (plain-duple splits only, e.g. an
    eighth note becomes two sixteenths) rather than ra_an's own default of
    (2, 3, 4): k=3/k=4 splits introduce a triplet grouping (e.g. a sixteenth
    note only divides evenly by 3, giving three 32nd-note triplets), which
    can read as an oddly nested tuplet against an otherwise straight passage.
    Pass ``ra_an_allowed_k=(2, 3, 4)`` to restore ra_an's normal behavior.

    Mechanism: run ra_an as normal, then diff its output against the input to
    find which output notes came from a split (see ``_group_by_source_note``).
    Every such note's pitch is pulled out, in onset order, into its own list
    and handed to ``pa(..., p_alter=pa_alter_prob)`` -- so instead of PA's
    usual "pick a fixed ~25% of notes" selection, *each* added note
    independently has probability ``pa_alter_prob`` of being altered (default
    1.0: every added note gets touched). An altered note lands up to
    ``pa_max_deviation`` semitones from its original pitch (or a nearby
    in-scale pitch, weighted by ``pa_p_diatonic``, if ``key_signature`` is
    given).

    A pattern where ra_an couldn't split anything (e.g. all notes too short,
    see ra_an's docstring) comes back with zero added notes -- pa() is not
    called, and the pattern is returned exactly as ra_an produced it.

    ``key_signature`` is passed straight through to ``pa()`` (0-11 major,
    12-23 minor, tonic pitch class -- see pitch_transforms.py's _build_scale).
    Left as None (pure chromatic alteration) by default. If you have a raw
    JSONL measure dict, don't pass its "key_signature" field directly --
    convert it first with ``get_key_sig(measure)`` (imported here from
    generate_bar_snippets.py): some older JSONLs stored minor keys as their
    *relative major's* pitch class instead of the minor tonic's own pitch
    class that pa_tt/pa expect (get_key_sig fixes this when present and is a
    no-op passthrough on correctly-encoded data, so it's always safe to call).
    """
    ra_an_out = R.ra_an(
        pattern, seed=seed, quantize=quantize, grid=grid, min_split_dur=min_split_dur,
        allowed_k=ra_an_allowed_k,
    )

    pat_sorted = sorted(pattern, key=lambda note: (note[1], note[0]))
    groups = _group_by_source_note(pat_sorted, ra_an_out)
    added_indices = [i for group in groups if len(group) > 1 for i in group]

    if not added_indices:
        return ra_an_out

    added_pitches = [ra_an_out[i][0] for i in added_indices]
    altered_pitches = pa(
        added_pitches,
        max_deviation=pa_max_deviation,
        key_signature=key_signature,
        p_diatonic=pa_p_diatonic,
        seed=seed,
        p_alter=pa_alter_prob,
    )

    out = list(ra_an_out)
    for i, new_pitch in zip(added_indices, altered_pitches):
        _, r, d = out[i]
        out[i] = (new_pitch, r, d)
    return out


# Default relative weights for rt_ra's random RA-family choice.
RA_FAMILY_WEIGHTS: Dict[str, float] = {"ra": 1 / 3, "ra_off": 1 / 3, "ra_an": 1 / 3}


def rt_ra(
    pattern: Pattern,
    *,
    alpha: Optional[float] = None,
    alpha_choices: Sequence[float] = (0.5, 2.0),
    seed: Optional[int] = None,
    ra_family_weights: Dict[str, float] = RA_FAMILY_WEIGHTS,
    grid: float = R.GRID,
    min_dur: float = R.MIN_SPLIT_DUR,
    min_candidate_dur: float = R.MIN_CANDIDATE_DUR,
    ra_an_allowed_k: Sequence[int] = (2, 3, 4),
) -> Pattern:
    """RT + RA: apply rt's augmentation/diminution (alpha > 1 augments,
    alpha < 1 diminishes), then one of {ra, ra_off, ra_an} chosen at random
    (weighted by ``ra_family_weights``, default uniform) on the result.

    ``alpha`` defaults to None, drawing a random value from
    ``random.Random(seed).choice(alpha_choices)`` instead -- (0.5, 2.0) by
    default, the canonical diminution/augmentation pair used throughout this
    codebase's demos (RT_DIM_ALPHA/RT_AUG_ALPHA in render_transforms.py,
    extract_features.py, viz_transform_media.py) -- a discrete 50/50 pick
    between exactly those two, not a continuous range. Pass a fixed
    ``alpha`` explicitly to disable the random draw, or a different
    ``alpha_choices`` to draw from a different discrete set.

    Both the alpha draw (when randomized) and the RA-family choice are made
    with the same ``random.Random(seed)`` instance, alpha first, so the
    whole call is reproducible: same seed -> same alpha, same choice, same
    alteration every time.

    ``rt`` doesn't quantize its output to the grid at all (see rt's
    docstring/rhythm_transform.py): for an augmenting alpha that's a whole
    number this is harmless (an integer multiple of a grid-aligned value is
    still grid-aligned), but a diminishing alpha (e.g. 0.5) can land off-grid
    for odd-tick-count notes -- the same half-tick issue discussed at length
    in ra_an's docstring. That's fine here: ra/ra_off/ra_an all quantize
    their own input internally now (via ``quantize_pattern``, which is
    monotonic by construction -- see its docstring in rhythm_transform.py),
    specifically because feeding them off-grid input used to be able to
    produce a genuine overlap, not just imprecision (two originally-touching
    notes can independently round to positions where the first's end lands
    past the second's onset) -- this is what originally broke rt_ra during
    testing, and is now fixed at the source in all three functions rather
    than patched here.
    """
    rng = random.Random(seed)
    if alpha is None:
        alpha = rng.choice(alpha_choices)
    rt_out = R.rt(pattern, alpha=alpha)

    names = list(ra_family_weights)
    weights = [ra_family_weights[name] for name in names]
    choice = rng.choices(names, weights=weights)[0]

    if choice == "ra":
        return R.ra(rt_out, seed=seed, grid=grid, min_dur=min_dur, min_candidate_dur=min_candidate_dur)
    elif choice == "ra_off":
        return R.ra_off(rt_out, seed=seed, grid=grid, min_dur=min_dur, min_candidate_dur=min_candidate_dur)
    else:
        return R.ra_an(
            rt_out, seed=seed, grid=grid, min_split_dur=min_dur,
            min_candidate_dur=min_candidate_dur, allowed_k=ra_an_allowed_k,
        )


def ci_pa(
    pattern: Pattern,
    *,
    max_deviation: int = 2,
    key_signature: Optional[int] = None,
    p_diatonic: float = 0.7,
    p_alter: Optional[float] = None,
    seed: Optional[int] = None,
) -> Pattern:
    """CI + PA: chromatic pitch inversion around the first note, then PA's
    pitch alteration on top of the inverted melody. Rhythm (onset/duration)
    is completely untouched -- this only ever remaps pitches.

    Pass ``key_signature`` (0-11 major, 12-23 minor -- see pitch_transforms.py's
    _build_scale, and get_key_sig() above for converting a raw JSONL measure's
    key_signature field) to get PA's diatonic-weighted alteration (in-scale
    "wrong notes" most of the time, weighted by ``p_diatonic``); leave it
    None for pure chromatic alteration. ``p_alter`` is passed straight
    through to ``pa()``: leave None for its default ~25%-of-notes selection,
    or set e.g. 1.0 to alter every note.

    The inversion itself is always chromatic here regardless of
    ``key_signature`` (mirrors around the first note's exact pitch, in
    semitones) -- see ``di_pa`` for a version whose *inversion* step is also
    diatonic (reflects in scale-degree space, needs a key signature).
    """
    pat_sorted = sorted(pattern, key=lambda note: (note[1], note[0]))
    pitches = [p for (p, _, _) in pat_sorted]
    inverted = invert(pitches)
    altered = pa(
        inverted,
        max_deviation=max_deviation,
        key_signature=key_signature,
        p_diatonic=p_diatonic,
        seed=seed,
        p_alter=p_alter,
    )
    return [(new_p, r, d) for new_p, (_, r, d) in zip(altered, pat_sorted)]


def di_pa(
    pattern: Pattern,
    *,
    max_deviation: int = 2,
    key_signature: Optional[int] = None,
    p_diatonic: float = 0.7,
    p_alter: Optional[float] = None,
    p_swap: float = 0.5,
    seed: Optional[int] = None,
) -> Pattern:
    """DI + PA: diatonic pitch inversion (reflects in scale-degree space
    around the first note, so a note 2 diatonic steps below the pivot maps
    to 2 steps above -- not the same as ci_pa's chromatic/semitone mirror),
    then PA's diatonic-weighted pitch alteration on top. Rhythm is
    completely untouched.

    Both steps need ``key_signature`` (0-11 major, 12-23 minor -- see
    pitch_transforms.py's _build_scale, and get_key_sig() above for
    converting a raw JSONL measure's key_signature field) to actually be
    diatonic. If it's None, both steps fall back to their no-key
    approximations instead of failing outright: inversion falls back to
    ``di_simple`` (negates each melodic interval, then stochastically snaps
    it to its diatonic "twin" with probability ``p_swap`` -- e.g. a minor
    3rd becomes a major 3rd -- as an approximation of staying in-scale
    without knowing the actual scale), and PA falls back to its own
    pure-chromatic behavior (same as passing key_signature=None to it
    directly). This mirrors the di/di_simple fallback already used in
    generate_bar_snippets.py's apply_transform.
    """
    pat_sorted = sorted(pattern, key=lambda note: (note[1], note[0]))
    pitches = [p for (p, _, _) in pat_sorted]

    inverted = di(pitches, key_signature=key_signature) if key_signature is not None else None
    if inverted is None:
        # di_simple (the keyless twin-swap approximation) was removed
        # 2026-07-14 -- exact chromatic inversion is the keyless fallback now.
        inverted = invert(pitches)

    altered = pa(
        inverted,
        max_deviation=max_deviation,
        key_signature=key_signature,
        p_diatonic=p_diatonic,
        seed=seed,
        p_alter=p_alter,
    )
    return [(new_p, r, d) for new_p, (_, r, d) in zip(altered, pat_sorted)]


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def _fmt(pattern: Pattern) -> str:
    return "[" + ", ".join(f"(p{p},r{r:g},d{d:g})" for (p, r, d) in pattern) + "]"


if __name__ == "__main__":
    ref = [
        (60, 0.0, 1.0), (62, 1.0, 1.0), (64, 2.0, 1.0), (65, 3.0, 1.0),
        (67, 4.0, 1.0), (69, 5.0, 1.0), (71, 6.0, 1.0), (72, 7.0, 1.0),
    ]
    print("REF        ", _fmt(ref))
    for seed in range(3):
        out = pa_ra_an(ref, seed=seed)
        print(f"PA+RA_AN s{seed}", _fmt(out))

    # sanity: notes ra_an didn't split must keep their original pitch exactly
    ra_an_out = R.ra_an(ref, seed=0, allowed_k=(2,))
    combined_out = pa_ra_an(ref, seed=0)
    pat_sorted = sorted(ref, key=lambda note: (note[1], note[0]))
    groups = _group_by_source_note(pat_sorted, ra_an_out)
    unsplit_indices = [i for group in groups if len(group) == 1 for i in group]
    assert all(ra_an_out[i][0] == combined_out[i][0] for i in unsplit_indices), (
        "PA must never touch a note ra_an didn't split"
    )
    print("\nAll combined-transform invariants hold.")


# ---------------------------------------------------------------------------
# FR: motivic fragmentation (fragment + sequence / fragment-only / truncation)
# ---------------------------------------------------------------------------
# Fragmentation takes a characteristic cell of a motif -- usually its HEAD
# (the recognizable opening gesture; real fragmentation develops the head far
# more often than the cadential tail, hence the 70% head bias below) -- and
# develops it, classically by repeating it in a SEQUENCE with each repetition
# transposed by a step. As a contrastive positive it asserts "a fragment of
# the motif embeds near the whole motif", which also directly attacks the
# strongest surface-stat shortcuts (n_notes / note_density / ioi / dur):
# fragment and parent disagree on all of them.
#
# Sizing: ~50% of the parent's span when the parent is short (<= 4 beats),
# ~25% when longer. Note floor: max(3 absolute, 20% of the parent's notes) --
# rather than fail, the fragment WIDENS (25% -> 50% -> 75%) until the floor is
# met; None only when nothing works (same None-fallback convention as
# pa_tt/di). Because fragments are picked by TIME SPAN, a rest-heavy span
# naturally catches few notes and the floor rejects/widens it, so rests are
# handled implicitly.

FR_GRID = R.GRID          # snap fragment boundaries to the same 12-division
                          # grid ra/ra_off/ra_an use -- divides evenly by 4
                          # (16ths) and 3 (triplets/compound meter), unlike a
                          # plain 0.25 (16th-note-only) grid
FR_MIN_NOTES_ABS = 2      # below this a fragment is graph-degenerate + generic
FR_MIN_NOTES_FRAC = 0.20  # fragment must keep >= this fraction of parent notes
FR_SHORT_SPAN_BEATS = 4.0 # parents up to this span fragment at 50%, else 25%


def _fr_span(pattern: Pattern) -> Tuple[float, float]:
    onsets = [r for _, r, _ in pattern]
    ends = [r + d for _, r, d in pattern]
    return min(onsets), max(ends)


def _fr_snap(x: float, grid: float = FR_GRID) -> float:
    return round(x / grid) * grid


def _fr_pick_fragment(pattern: Pattern, rng: random.Random,
                       min_notes_frac: float, min_notes_abs: int,
                       max_widen_frac: float = 0.75):
    """Choose a head- or tail cell meeting the note floor. Returns
    (frag_notes, frag_start, frag_dur) or None. max_widen_frac caps how far
    the widen-rather-than-fail search is allowed to go (fr_single passes 0.5
    -- past that it's no longer "a fragment", it's most of the parent, which
    made small parents produce output identical to fr_truncate)."""
    start, end = _fr_span(pattern)
    total = end - start
    if total <= 0:
        return None
    n = len(pattern)
    floor = max(min_notes_abs, int(min_notes_frac * n + 0.999))  # ceil
    if n < floor:
        return None

    target = 0.5 if total <= FR_SHORT_SPAN_BEATS else 0.25
    from_head = rng.random() < 0.5   # head/tail cells equally likely
    candidates = sorted(f for f in {target, 0.5, 0.75} if f <= max_widen_frac)
    for frac in candidates:
        frag_dur = _fr_snap(total * frac)
        if frag_dur <= 0:
            continue
        if from_head:
            lo, hi = start, start + frag_dur
        else:
            lo, hi = end - frag_dur, end
        frag = [(p, r, d) for p, r, d in pattern if lo <= r < hi]
        if len(frag) >= floor:
            return frag, lo, frag_dur
    return None


def _fr_transpose(frag: Pattern, steps: int, key_signature: Optional[int]) -> Pattern:
    """Transpose by `steps` diatonic steps (key known) or 2*steps semitones
    (chromatic fallback -- a whole step per sequence repetition, the typical
    sequence interval)."""
    if key_signature is not None:
        scale = _build_scale(key_signature)
        tonic_pc = scale[0]
        out = []
        for p, r, d in frag:
            rel = p - tonic_pc
            octave = rel // 12
            # nearest scale degree (chromatic notes snap to the closest one)
            deg = min(range(7), key=lambda i: abs((rel % 12) - (scale[i] - tonic_pc) % 12))
            pos = octave * 7 + deg + steps
            new_oct, new_deg = divmod(pos, 7)
            new_p = tonic_pc + new_oct * 12 + (scale[new_deg] - tonic_pc) % 12
            out.append((clamp_pitch(new_p), r, d))
        return out
    return [(clamp_pitch(p + 2 * steps), r, d) for p, r, d in frag]


def fr_seq(pattern: Pattern, *, seed: Optional[int] = None,
           key_signature: Optional[int] = None,
           min_notes_frac: float = FR_MIN_NOTES_FRAC,
           min_notes_abs: int = FR_MIN_NOTES_ABS,
           max_repeats: int = 4) -> Optional[Pattern]:
    """Fragment + sequence: tile the fragment cell across the parent's span,
    transposing each repetition cumulatively by one step in a seeded
    direction. Returns None when no fragment meets the note floor."""
    if not pattern:
        return None
    rng = random.Random(seed)
    picked = _fr_pick_fragment(sorted(pattern, key=lambda t: t[1]),
                                rng, min_notes_frac, min_notes_abs)
    if picked is None:
        return None
    frag, frag_start, frag_dur = picked
    start, end = _fr_span(pattern)
    total = end - start

    n_rep = max(2, min(max_repeats, int(total // frag_dur)))
    direction = rng.choice([-1, 1])
    out: Pattern = []
    for i in range(n_rep):
        shifted = [(p, start + i * frag_dur + (r - frag_start), d) for p, r, d in frag]
        out.extend(_fr_transpose(shifted, direction * i, key_signature))
    return sorted(out, key=lambda t: t[1])


def fr_single(pattern: Pattern, *, seed: Optional[int] = None,
              key_signature: Optional[int] = None,
              min_notes_frac: float = FR_MIN_NOTES_FRAC,
              min_notes_abs: int = FR_MIN_NOTES_ABS) -> Optional[Pattern]:
    """Just the fragment cell, re-anchored at the parent's start -- maximal
    n_notes/density change, the strongest 'part == whole' assertion.

    Sized by NOTE COUNT rather than time span (2026-07-17), same reasoning
    as fr_trunc_head/fr_trunc_tail (which share this fix): a time-span-based
    fragment size scoops up a wildly different number of notes depending on
    local rhythmic density -- for short, dense notes (e.g. pop909, mean note
    ~0.5 beats) a time cut can land mid-cluster and grab far more or far
    fewer notes than intended, making the transform's effective difficulty
    swing with how rhythmically dense the source material happens to be
    instead of staying comparable across datasets. Deliberately NOT sharing
    _fr_pick_fragment with fr_seq here: fr_seq genuinely needs a time
    duration (frag_dur) to know how far to space each tiled repetition, so
    that helper stays span-based for fr_seq's sake."""
    if not pattern:
        return None
    rng = random.Random(seed)
    sorted_pat = sorted(pattern, key=lambda t: t[1])
    n = len(sorted_pat)
    floor = max(min_notes_abs, int(min_notes_frac * n + 0.999))  # ceil
    if n < floor:
        return None

    start, end = _fr_span(sorted_pat)
    total = end - start
    target = 0.5 if total <= FR_SHORT_SPAN_BEATS else 0.25
    from_head = rng.random() < 0.5   # head/tail cells equally likely
    max_widen_frac = 0.5             # past this it's not "a fragment" anymore
    candidates = sorted(f for f in {target, 0.5} if f <= max_widen_frac)
    for frac in candidates:
        frag_size = max(1, round(n * frac))
        if frag_size < floor:
            continue
        frag = sorted_pat[:frag_size] if from_head else sorted_pat[-frag_size:]
        frag_start = frag[0][1]
        return [(p, start + (r - frag_start), d) for p, r, d in frag]
    # every fraction-based size undershot the floor (typical for short-span,
    # low-n windows -- see docstring/2026-07-18 fix) -- take exactly `floor`
    # notes instead of failing outright. n >= floor is already guaranteed by
    # the check above, so this always succeeds when the earlier sizes don't.
    frag = sorted_pat[:floor] if from_head else sorted_pat[-floor:]
    frag_start = frag[0][1]
    return [(p, start + (r - frag_start), d) for p, r, d in frag]


def fr_trunc_tail(pattern: Pattern, *, seed: Optional[int] = None,
                   key_signature: Optional[int] = None,
                   drop_frac: float = 0.25,
                   min_notes_abs: int = FR_MIN_NOTES_ABS) -> Optional[Pattern]:
    """Gentle curriculum variant ('remove less of the original'): drop the
    LAST drop_frac fraction of NOTES (by onset order), keeping the head
    untouched. Split out from the old coin-flip fr_truncate (2026-07-16) so
    head- and tail-truncation can be evaluated/trained on separately -- a
    motif's head and tail aren't interchangeable (the head is usually the
    identifying gesture, the tail often just a cadence), so lumping both
    directions into one transform hid whether the model handles them
    differently.

    Changed to cut by NOTE COUNT rather than time span (2026-07-17): a fixed
    25%-of-span cut removes a wildly different number of notes depending on
    local rhythmic density -- for a dataset with short, dense notes (e.g.
    pop909, mean note ~0.5 beats) a span cut can land in the middle of a
    packed cluster and gut far more than 25% of the actual content, while
    for long-note genres (bachchorales, ~1.0 beats) the same span cut barely
    touches anything. Cutting by count keeps the transform's difficulty
    comparable across datasets instead of scaling with how rhythmically
    dense the source material happens to be."""
    if not pattern:
        return None
    sorted_pat = sorted(pattern, key=lambda t: t[1])
    n = len(sorted_pat)
    n_drop = round(drop_frac * n)
    if n_drop <= 0:
        return None
    kept = sorted_pat[: n - n_drop]
    if len(kept) < min_notes_abs or len(kept) == n:
        return None
    return kept


def fr_trunc_head(pattern: Pattern, *, seed: Optional[int] = None,
                   key_signature: Optional[int] = None,
                   drop_frac: float = 0.25,
                   min_notes_abs: int = FR_MIN_NOTES_ABS) -> Optional[Pattern]:
    """Same as fr_trunc_tail but drops the FIRST drop_frac fraction of notes
    (by onset order) instead, keeping the tail untouched."""
    if not pattern:
        return None
    sorted_pat = sorted(pattern, key=lambda t: t[1])
    n = len(sorted_pat)
    n_drop = round(drop_frac * n)
    if n_drop <= 0:
        return None
    kept = sorted_pat[n_drop:]
    if len(kept) < min_notes_abs or len(kept) == n:
        return None
    return kept
