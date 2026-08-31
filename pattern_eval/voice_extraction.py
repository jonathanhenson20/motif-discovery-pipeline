#!/usr/bin/env python3
"""
voice_extraction.py

Splits a polyphonic URPattern piece_dict into several monophonic-per-stream
piece_dicts, so the existing single-voice windowing/embedding/scoring pipeline
(make_windows, dominant_motif, embed, evaluate, ...) can run on each stream
independently and then be pooled -- instead of embedding one blended graph
across all simultaneous voices.

Two modes:
  split_by_part(piece_dict)       -- clean case: real, already-separate
      instrument tracks (chamber music). One monophonic stream per `part` id,
      straight passthrough (assumes each individual part has no internal
      chords -- true for genuinely separate instruments).
  derive_rank_voices(piece_dict)  -- messy case: a single "part" (e.g. one
      piano staff/hand) with real internal polyphony (chords). Pools ALL
      parts together and re-derives up to 4 monophonic streams by pitch rank
      (highest / 2nd-highest / 2nd-lowest / lowest) at each simultaneity,
      using nearest-pitch continuity to resolve ambiguity so a stream tracks
      one voice's contour even through register crossing, rather than being
      pinned to a fixed pitch band.
"""

from __future__ import annotations

import copy
from collections import defaultdict


def split_by_part(piece_dict: dict) -> dict[int, dict]:
    """Return {part_id: piece_dict} where each piece_dict's measures only
    contain that part's notes. Trivial filter -- no reassignment logic needed
    since each part is already a separate, genuine voice."""
    parts = sorted({n.get("part", 0) for m in piece_dict["measures"] for n in m.get("notes", [])})
    out = {}
    for p in parts:
        pd = copy.deepcopy(piece_dict)
        for m in pd["measures"]:
            m["notes"] = [n for n in m["notes"] if n.get("part", 0) == p]
        out[p] = pd
    return out


def detect_time_sig_changes(piece_dict: dict, denominator: int = 4) -> list[tuple[float, str]]:
    """Auto-detect every meter change from measure durations (our JSON has NO
    explicit time-signature field anywhere -- confirmed, only "start"/"dur"/
    "num" per measure -- so this is the only source of truth available).
    Returns [(start_beat, "N/denominator"), ...] ready for parts_to_midi's
    time_sig_changes, one entry per DISTINCT duration, in piece order.

    What this can automate: never missing a meter change again (every
    "measures[i].dur != measures[i-1].dur" transition gets its own entry).
    What it can't automate: which conventional denominator the piece is
    actually notated in. `dur` is always in quarter-note-equivalent beats, so
    the same 3.0 could be notated as 3/4 OR 6/8 (2 groups of 3 eighth notes,
    same total duration, different feel/emphasis) -- that distinction isn't
    recoverable from duration alone, it requires knowing the piece (e.g.
    Schoenberg op25 prelude is 6/8, not 3/4 -- pass denominator=8 for that
    piece specifically). Default denominator=4 is right for the common case
    (Corelli, Mozart -- their raw durations already map directly to 3/4, 4/4).
    """
    changes = []
    prev_dur = None
    for m in piece_dict["measures"]:
        dur = float(m.get("dur", 4))
        if dur != prev_dur:
            numerator = int(round(dur * (denominator / 4)))
            changes.append((float(m["start"]), f"{numerator}/{denominator}"))
            prev_dur = dur
    return changes


def parts_to_midi(named_patterns: dict, out_path, tempo: int = 100, time_sig: str = "4/4",
                   time_sig_changes: list | None = None):
    """Multi-track MIDI: one Instrument per (name, pattern) entry, all sharing
    the SAME absolute timeline (no per-part anchor_zero) so they stay aligned
    with each other and with the original piece's measure positions.

    Do NOT reuse rhythm_transform.pattern_to_midi for a multi-voice combined
    view -- it only ever writes a single track, and its end-time truncation
    (each note's end clipped to the next note's start) assumes monophonic
    input. Feeding it several parts' worth of simultaneous notes flattened
    into one stream mangles any measure with real polyphony (rests inside one
    part, tied notes, etc. all get clipped against notes from OTHER parts).

    time_sig_changes: optional list of (start_beat, "N/D") tuples for pieces
    whose meter changes mid-piece (e.g. Schoenberg op25 prelude: 6/8 for most
    of the piece, 4/8 for measures 24-25). Overrides `time_sig` when given;
    the first entry should start at beat 0.
    """
    import miditoolkit
    from pathlib import Path

    tpb = 480
    midi = miditoolkit.MidiFile(ticks_per_beat=tpb)
    midi.tempo_changes = [miditoolkit.TempoChange(tempo, 0)]
    changes = time_sig_changes if time_sig_changes else [(0.0, time_sig)]
    ts_list = []
    for start_beat, ts_str in changes:
        try:
            num_str, den_str = ts_str.split("/")
            ts_list.append(miditoolkit.TimeSignature(
                numerator=int(num_str), denominator=int(den_str),
                time=int(round(start_beat * tpb))))
        except Exception:
            continue
    if ts_list:
        midi.time_signature_changes = ts_list

    instruments = []
    for track_idx, (name, pattern) in enumerate(named_patterns.items()):
        inst = miditoolkit.Instrument(program=0, is_drum=False, name=str(name))
        sorted_pat = sorted(pattern, key=lambda n: (n[1], n[0]))
        for p, r, d in sorted_pat:
            start = max(int(round(r * tpb)), 0)
            end = max(int(round((r + d) * tpb)), start + 1)
            inst.notes.append(miditoolkit.Note(velocity=80, pitch=int(p), start=start, end=end))
        instruments.append(inst)
    midi.instruments = instruments

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    midi.dump(str(out_path))
    return out_path


STREAM_NAMES = ["soprano", "alto", "tenor", "bass"]

# Role list, top-to-bottom pitch, for N simultaneous notes within ONE hand.
# Right hand anchors at soprano and grows downward as N increases; left hand
# anchors at bass and grows upward -- this lets a low right-hand note become
# "tenor" and a high left-hand note become "alto" for genuine within-hand
# chords, without any cross-hand comparison (which was the original bug: an
# isolated low LEFT-hand dyad had its top note forced into "highest" just
# because it was #1 by rank, even though "highest"'s whole history was two
# octaves up in the right hand -- see the case study in the git history / prior
# discussion for the exact measure-2 and measure-3 examples this was built to fix).
_ROLE_ORDER = ["soprano", "alto", "tenor", "bass"]


def _roles_for_hand(hand: str, count: int) -> list[str]:
    """`count` role names, top-to-bottom pitch, for `count` simultaneous notes
    in one hand. count > 4 is handled by the caller (extremes always kept,
    middle notes best-fit/dropped) since there are only 4 named roles."""
    if hand == "right":
        return _ROLE_ORDER[:min(count, 4)]
    else:
        return _ROLE_ORDER[max(4 - count, 0):]


# Per-hand slot priority: the hand's own two "natural" roles come first, then
# the neighboring hand's roles as spillover for genuine 3+-voice chords within
# one hand (a very low right-hand note can be "tenor", a very high left-hand
# note can be "alto" -- see _roles_for_hand's original docstring reasoning,
# now reused as a priority order instead of a fixed count->roles table).
_HAND_SLOT_PRIORITY = {
    "right": ["soprano", "alto", "tenor", "bass"],
    "left":  ["bass", "tenor", "alto", "soprano"],
}
_HAND_PRIMARY_SLOT = {"right": "soprano", "left": "bass"}
_HAND_SECONDARY_SLOT = {"right": "alto", "left": "tenor"}
# top-to-bottom PITCH order for a hand's natural pair -- NOT the same as
# (primary, secondary) above. primary/secondary encodes "which role to
# default to when only one note is ambiguously placed" (bass is left hand's
# typical/default role). Pitch order encodes "which role is actually higher"
# (tenor sits above bass). For the right hand these coincide (soprano is both
# primary and the higher pitch) -- for the left hand they don't, and using
# (primary, secondary) order to zip against high-to-low sorted notes was
# exactly backwards: it gave the HIGHER pitch to bass and the LOWER pitch to
# tenor whenever both were freshly free. Confirmed via trace, measure 2.
_HAND_PITCH_ORDER = {"right": ["soprano", "alto"], "left": ["tenor", "bass"]}


def _assign_natural(hand, group, free_slots, occupied_until, last_pitch, stream_notes):
    """Assign up to 2 notes from `group` (already sorted high->low pitch) to
    this hand's own two natural slots. Returns the leftover notes (beyond 2,
    or beyond however many natural slots are actually free) that still need a
    spillover slot from the caller's pooling step.

    Tenor/alto are defined relative to an ACTIVELY SOUNDING bass/soprano, not
    as an independent identity to be guessed at: if this hand plays a single
    note while the other natural slot is still occupied by an earlier note
    that hasn't finished sustaining yet, the new note genuinely can't take
    that slot too -- it's forced into the other role (the general case
    below, via `occupied_until`), which is exactly what gives inner voices
    their real, independent movement (a bass note holds while an upper line
    keeps moving above it). If NEITHER slot is occupied -- nothing is
    actively sounding to be "above" or "below" -- there is no distinguishing
    evidence at all, so the note simply IS the hand's outer voice (soprano
    for right, bass for left) by definition, not a guess.
    """
    primary, secondary = _HAND_PRIMARY_SLOT[hand], _HAND_SECONDARY_SLOT[hand]
    natural_free = [r for r in (primary, secondary) if r in free_slots]

    if len(group) == 1 and len(natural_free) == 2:
        end, pitch, note_ref, m_idx = group[0]
        role = primary
        stream_notes[role].append((note_ref, m_idx))
        occupied_until[role] = end
        last_pitch[role] = pitch
        return []

    # general case: a real chord (2+ notes, split by pitch order) or a
    # forced single (only 1 natural slot free because the other is still
    # sustaining) -- both are real evidence, never a guess.
    pitch_ordered_free = [r for r in _HAND_PITCH_ORDER[hand] if r in natural_free]
    leftover = []
    remaining = list(group)
    for role in pitch_ordered_free:
        if not remaining:
            break
        end, pitch, note_ref, m_idx = remaining.pop(0)
        stream_notes[role].append((note_ref, m_idx))
        occupied_until[role] = end
        last_pitch[role] = pitch
    leftover.extend(remaining)
    return leftover


def derive_rank_voices(piece_dict: dict) -> dict[str, dict]:
    """Split into soprano/alto/tenor/bass, sweeping BOTH hands together in
    global onset order with ONE shared notion of slot occupancy (a slot stays
    "taken" for as long as its note is sustaining, not just at its exact
    onset -- this is what correctly handles sustained/held notes and rests
    without a special case for either).

    Per onset: each hand claims its own two natural slots first (soprano/alto
    for the right hand, tenor/bass for the left) -- these never conflict with
    each other by construction. Any notes beyond a hand's natural 2 (a
    genuine 3+-voice chord within one hand) are spillover candidates; ALL
    spillover candidates from BOTH hands at this onset are then pooled and
    assigned to whatever roles are still free, by absolute rank, dropping
    anything beyond the 4 available roles. Processing both hands together
    (not independently) is what prevents two different hands from
    independently claiming the same spillover role at the same instant --
    which is a real, if rare, event (measure 17 of the Schoenberg prelude has
    a 3-note right-hand chord and a 3-note left-hand chord at the same onset,
    6 notes total, both hands trying to spill into the other's territory).
    """
    events = []
    for m_idx, m in enumerate(piece_dict["measures"]):
        m_start = m.get("start", 0)
        for n in m.get("notes", []):
            if n.get("drum", False):
                continue
            start = round(m_start + n.get("start", 0), 6)
            end = round(start + n.get("dur", 0), 6)
            hand = "right" if n.get("part", 0) == 0 else "left"
            events.append((hand, start, end, n["pitch"], n, m_idx))

    by_onset = defaultdict(lambda: defaultdict(list))
    for hand, start, end, pitch, n, m_idx in events:
        by_onset[start][hand].append((end, pitch, n, m_idx))

    stream_notes = {name: [] for name in STREAM_NAMES}
    occupied_until = {}
    last_pitch = {}

    for onset in sorted(by_onset.keys()):
        for role in list(occupied_until.keys()):
            if occupied_until[role] <= onset:
                del occupied_until[role]
        free_slots = [r for r in STREAM_NAMES if r not in occupied_until]

        spillover_pool = []
        for hand in ("right", "left"):
            group = sorted(by_onset[onset].get(hand, []), key=lambda t: -t[1])
            if not group:
                continue
            leftover = _assign_natural(hand, group, free_slots, occupied_until, last_pitch, stream_notes)
            spillover_pool.extend(leftover)
            free_slots = [r for r in STREAM_NAMES if r not in occupied_until]

        if spillover_pool:
            spillover_pool.sort(key=lambda t: -t[1])  # high -> low pitch
            for (end, pitch, note_ref, m_idx), role in zip(spillover_pool, free_slots):
                stream_notes[role].append((note_ref, m_idx))
                occupied_until[role] = end
                last_pitch[role] = pitch
            # anything beyond len(free_slots) is dropped -- see docstring

    # build one piece_dict per stream, notes placed back into their original measure
    out = {}
    for name in STREAM_NAMES:
        pd = copy.deepcopy(piece_dict)
        notes_by_measure = defaultdict(list)
        for note_ref, m_idx in stream_notes[name]:
            notes_by_measure[m_idx].append(note_ref)
        for m_idx, m in enumerate(pd["measures"]):
            m["notes"] = sorted(notes_by_measure.get(m_idx, []), key=lambda n: n.get("start", 0))
        out[name] = pd
    return out
