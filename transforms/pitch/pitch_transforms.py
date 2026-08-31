"""
pitch_transforms.py

Standalone pitch transformation functions based on formal definitions.

Input/output: list of MIDI pitch integers representing a melody pattern.
All functions operate on absolute MIDI pitch values (0-127).

Transformations implemented:
    sp_pt   - Same pitch / parallel transposition
    invert  - Pitch inversion
    retrograde - Pitch retrograde
    pa      - Pitch alteration (random per-note perturbation)
    pa_tt   - Tonal transposition (stub - requires key signature)
"""

from typing import List, Optional
import random


# ---------------------------------------------------------------------------
# Normalization helpers (from formal definitions)
# ---------------------------------------------------------------------------

def normalize_pitches(pitches: List[int]) -> List[int]:
    """
    Compute normalized pitch intervals relative to first note.
    tilde_p_i = p_i - p_1
    """
    if not pitches:
        return []
    p1 = pitches[0]
    return [p - p1 for p in pitches]


def denormalize_pitches(norm_pitches: List[int], p1: int) -> List[int]:
    """
    Convert normalized intervals back to absolute pitches.
    p_i = tilde_p_i + p_1
    """
    return [np + p1 for np in norm_pitches]


def clamp_pitch(p: int, lo: int = 0, hi: int = 127) -> int:
    """Clamp MIDI pitch to valid range."""
    return max(lo, min(hi, p))


# ---------------------------------------------------------------------------
# SP-PT: Same pitch / parallel transposition
# ---------------------------------------------------------------------------

def sp_pt(pitches: List[int], k: int) -> List[int]:
    """
    Parallel transposition by constant k semitones.

    Definition:
        p_i^pattern = p_i^ref + k
        where k = p_1^pattern - p_1^ref is constant for all i.

    Args:
        pitches: list of MIDI pitch values
        k: transposition interval in semitones (positive = up, negative = down)

    Returns:
        Transposed pitch list
    """
    return [clamp_pitch(p + k) for p in pitches]


# ---------------------------------------------------------------------------
# I: Pitch inversion
# ---------------------------------------------------------------------------

def invert(pitches: List[int]) -> List[int]:
    """
    Chromatic pitch inversion around the first note.

    Definition:
        tilde_p_i^pattern = -tilde_p_i^ref  for all i
    Equivalently:
        p_i^pattern = 2*p_1 - p_i^ref

    Args:
        pitches: list of MIDI pitch values

    Returns:
        Inverted pitch list (mirrored around first note)
    """
    if not pitches:
        return []
    p1 = pitches[0]
    norm = normalize_pitches(pitches)
    inv_norm = [-p for p in norm]
    return [clamp_pitch(p1 + ip) for ip in inv_norm]


# ---------------------------------------------------------------------------
# PR: Pitch retrograde
# ---------------------------------------------------------------------------

def retrograde(pitches: List[int]) -> List[int]:
    """
    Pitch retrograde: reverse pitch sequence, re-normalize from new first note.

    Definition:
        tilde_p_i^pattern = p_n^ref - p_{n+1-i}^ref

    Steps:
        1. Reverse the pitch sequence
        2. Re-normalize from the new first note (originally the last note)

    Args:
        pitches: list of MIDI pitch values

    Returns:
        Retrograde pitch list
    """
    if not pitches:
        return []
    reversed_pitches = list(reversed(pitches))
    p1_new = reversed_pitches[0]
    norm = normalize_pitches(reversed_pitches)
    return [clamp_pitch(p1_new + np) for np in norm]


# ---------------------------------------------------------------------------
# PA: Pitch alteration (random per-note perturbation)
# ---------------------------------------------------------------------------
def _nearby_diatonic_pitches(pitch: int, scale: list, max_deviation: int) -> List[int]:
    """Every in-scale pitch within max_deviation semitones of `pitch`
    (excluding `pitch` itself). `scale` is a list of pitch CLASSES (0-11),
    as returned by _build_scale."""
    return [p for d in range(-max_deviation, max_deviation + 1) if d != 0
            for p in [pitch + d] if p % 12 in scale]


def pa(pitches: List[int], max_deviation: int = 3, key_signature: Optional[int] = None,
       p_diatonic: float = 0.7, seed: Optional[int] = None,
       p_alter: Optional[float] = None) -> List[int]:
    """
    Pitch alteration: alter up to 25% of notes by a small random amount.

    Definition:
        tilde_p_i^pattern = tilde_p_i^ref + k_i
        where k_i != 0 for floor(n * 0.25) notes (at least 1), k_j = 0 for all others.

    n_alter = max(1, floor(n / 4)) -- the floor(n/4) count is enforced to be
    at least 1 so short patterns (n=2 or 3, where floor(n/4)=0) still get a
    real alteration instead of silently becoming a no-op.

    With ``p_alter`` given, selection changes instead to an independent draw
    per note (including the first): each note has probability ``p_alter`` of
    being altered, rather than picking exactly floor(n*0.25) notes with the
    first excluded. Useful when ``pitches`` isn't a full melody needing a
    fixed normalization anchor but e.g. some other caller's subset of notes
    where most or all of them should plausibly be touched. Default
    (``p_alter=None``) leaves the original floor(n/4)-notes behavior above
    unchanged.

    With key_signature given, each altered note has probability p_diatonic
    of landing on a nearby IN-SCALE pitch instead of a purely chromatic one
    -- weighted toward musically plausible "wrong notes" (staying in key)
    while still allowing genuine chromatic alterations the rest of the time.
    Falls back to pure chromatic alteration (the original behavior) when no
    key_signature is available, or when a note happens to have no in-scale
    neighbor within max_deviation semitones.
    """
    if not pitches or len(pitches) == 1:
        return pitches[:]

    rng = random.Random(seed)
    n = len(pitches)

    if p_alter is not None:
        to_alter = [i for i in range(n) if rng.random() < p_alter]
    else:
        n_alter = max(1, n // 4)
        # pick notes to alter (not the first, to preserve normalization anchor)
        candidates = list(range(1, n))
        to_alter = rng.sample(candidates, min(n_alter, len(candidates)))

    scale = _build_scale(key_signature) if key_signature is not None else None

    result = pitches[:]
    for idx in to_alter:
        diatonic_choices = _nearby_diatonic_pitches(result[idx], scale, max_deviation) if scale else []
        if diatonic_choices and rng.random() < p_diatonic:
            new_pitch = rng.choice(diatonic_choices)
        else:
            deviation = rng.choice(
                [d for d in range(-max_deviation, max_deviation + 1) if d != 0]
            )
            new_pitch = result[idx] + deviation
        result[idx] = clamp_pitch(new_pitch)
    return result

# ---------------------------------------------------------------------------
# PA-TT: Tonal transposition
# ---------------------------------------------------------------------------

# Key signature encoding:
#   0-11  = major key (tonic pitch class 0=C, 1=C#, ..., 11=B)
#   12-23 = minor key (tonic pitch class 0=C, 1=C# ... stored as tonic+12)
#
# Scales (interval pattern from tonic):
MAJOR_SCALE         = [0, 2, 4, 5, 7, 9, 11]
HARMONIC_MINOR_SCALE = [0, 2, 3, 5, 7, 8, 11]


def _build_scale(key_signature: int) -> list:
    """
    Build diatonic scale pitch classes from a 0-23 key_signature.
    0-11  → major scale from tonic=key_signature
    12-23 → harmonic minor scale from tonic=key_signature-12
    """
    if key_signature < 12:
        tonic = key_signature
        intervals = MAJOR_SCALE
    else:
        tonic = key_signature - 12
        intervals = HARMONIC_MINOR_SCALE
    return [(tonic + s) % 12 for s in intervals]


def _scale_degree(pitch: int, scale: list) -> int:
    """Map a pitch to its nearest scale degree (0-6)."""
    pc = pitch % 12
    return min(range(7), key=lambda j: abs(pc - scale[j]))


def pa_tt(pitches: List[int], key_signature: int, n: int) -> Optional[List[int]]:
    """
    Tonal transposition by n diatonic steps.

    Args:
        pitches: list of MIDI pitch values
        key_signature: 0-11 = major, 12-23 = minor (tonic = ks-12), or None
        n: number of diatonic steps to transpose

    Returns:
        Tonally transposed pitch list, or None if key_signature is None
    """
    if key_signature is None:
        return None
    if not pitches:
        return []

    scale    = _build_scale(key_signature)
    tonic_pc = scale[0]

    result = []
    for p in pitches:
        deg     = _scale_degree(p, scale)
        pos     = ((p - tonic_pc) // 12) * 7 + deg
        new_pos = pos + n
        new_oct = new_pos // 7
        new_deg = new_pos % 7
        new_pc  = scale[new_deg]
        new_p   = tonic_pc + new_oct * 12 + (new_pc - tonic_pc) % 12
        result.append(clamp_pitch(new_p))
    return result


# ---------------------------------------------------------------------------
# CI: Chromatic inversion (alias for invert)
# ---------------------------------------------------------------------------

# ci is the same as invert — explicit alias for consistency with di naming.
# NOTE: pa_tt_simple and di_simple (the key-free interval-twin-swap
# approximations) were removed entirely 2026-07-14 -- callers that used them
# as keyless fallbacks now fall back to ci (exact, key-free) or sp_pt instead.
ci = invert


# ---------------------------------------------------------------------------
# DI: Diatonic inversion around the first note
# ---------------------------------------------------------------------------

def di(pitches: List[int], key_signature: int) -> Optional[List[int]]:
    """
    Diatonic inversion around the first note (in scale-degree space).

    Computes each note's absolute diatonic position (accounting for octave),
    reflects it around the pivot's position, then reconstructs the pitch.
    This preserves correct melodic contour: a note 2 steps below the pivot
    maps to 2 steps above, not to the nearest occurrence of that pitch class.

    Absolute diatonic position: ((p - tonic_pc) // 12) * 7 + degree

    Args:
        pitches: list of MIDI pitch values
        key_signature: 0-11 = major, 12-23 = minor (tonic = ks-12)

    Returns:
        Diatonically inverted pitch list, or None if key_signature is None
    """
    if key_signature is None:
        return None
    if not pitches:
        return []

    scale = _build_scale(key_signature)
    tonic_pc = scale[0]

    def diatonic_pos(p):
        deg = _scale_degree(p, scale)
        return ((p - tonic_pc) // 12) * 7 + deg

    pivot_pos = diatonic_pos(pitches[0])

    result = []
    for p in pitches:
        new_pos  = 2 * pivot_pos - diatonic_pos(p)
        new_oct  = new_pos // 7
        new_deg  = new_pos % 7
        new_pc   = scale[new_deg]
        new_p    = tonic_pc + new_oct * 12 + (new_pc - tonic_pc) % 12
        result.append(clamp_pitch(new_p))
    return result


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Example: C major scale fragment C D E F (MIDI 60 62 64 65)
    ref = [60, 62, 64, 65]
    print("Reference:          ", ref)
    print("SP-PT (+5):         ", sp_pt(ref, 5))       # F G A Bb
    print("SP-PT (-2):         ", sp_pt(ref, -2))      # Bb C D Eb
    print("PA-TT (C major, n=1):", pa_tt(ref, key_signature=0, n=1))  # D E F G
    print("Inversion:          ", invert(ref))          # 60 58 56 55
    print("Retrograde:         ", retrograde(ref))      # 65 64 62 60 (F E D C)
    print("PA (max_dev=2):     ", pa(ref, max_deviation=2, seed=42))

    # verify normalization
    norm = normalize_pitches(ref)
    print("\nNormalized ref:     ", norm)               # [0, 2, 4, 5]
    print("Inversion (norm):   ", [-p for p in norm])  # [0, -2, -4, -5]
