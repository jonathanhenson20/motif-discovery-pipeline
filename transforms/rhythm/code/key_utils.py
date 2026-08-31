#!/usr/bin/env python3
"""Utilities for converting key signature strings to pitch classes and modes."""

NOTE_TO_PC = {
    "C": 0,
    "C#": 1,
    "Db": 1,
    "D": 2,
    "D#": 3,
    "Eb": 3,
    "E": 4,
    "Fb": 4,
    "E#": 5,
    "F": 5,
    "F#": 6,
    "Gb": 6,
    "G": 7,
    "G#": 8,
    "Ab": 8,
    "A": 9,
    "A#": 10,
    "Bb": 10,
    "B": 11,
    "Cb": 11,
}

IGNORED_MODES = {
    "dor",
    "dorian",
    "mix",
    "mixolydian",
    "phr",
    "phrygian",
    "lyd",
    "lydian",
    "loc",
    "locrian",
}

# Circle of fifths: sharps (+) or flats (-) to major key pitch class.
SHARPS_TO_KEY = {
    0: 0,
    1: 7,
    2: 2,
    3: 9,
    4: 4,
    5: 11,
    6: 6,
    7: 1,
    -1: 5,
    -2: 10,
    -3: 3,
    -4: 8,
    -5: 1,
    -6: 6,
    -7: 11,
}


def minor_to_relative_major(pc):
    """Minor tonic + 3 semitones gives the relative major tonic."""
    return (pc + 3) % 12


def relative_major_to_minor_tonic(rel_pc: int) -> int:
    """Relative-major pitch class -> minor tonic pitch class (0-11)."""
    return (rel_pc - 3) % 12


def key_to_tonic_mode(key_str):
    """Convert a key string to Jonathan's tonic_mode encoding (0-23).

    0-11  = major tonic pitch class (C=0 .. B=11)
    12-23 = minor tonic pitch class + 12 (Am=21, Em=16, ..)

    Also returns ``mode`` as ``"major"`` or ``"minor"`` for readability.
    Harmonic minor is assumed at transposition time, not stored here.
    """
    if key_str is None:
        return None, None
    if isinstance(key_str, int):
        if 0 <= key_str <= 23:
            return key_str, ("minor" if key_str >= 12 else "major")
        return None, None

    rel_pc, mode = key_to_number(key_str)
    if rel_pc is None:
        return None, None
    if mode == "minor":
        return relative_major_to_minor_tonic(rel_pc) + 12, mode
    return rel_pc, mode


def key_to_number(key_str):
    """Convert a key string to (relative_major_pitch_class, mode)."""
    if key_str is None:
        return None, None
    if isinstance(key_str, int):
        return (key_str, "major") if 0 <= key_str <= 11 else (None, None)

    key_str = str(key_str).strip()
    if not key_str:
        return None, None

    if key_str.startswith("keysig:"):
        try:
            sharps = int(key_str.split(":", 1)[1])
        except ValueError:
            return None, None
        return SHARPS_TO_KEY.get(sharps), "major"

    key_str = key_str.replace("-", "b")

    if ":" in key_str:
        root, mode = key_str.split(":", 1)
        return _convert_root_and_mode(root.strip(), mode.strip().lower())

    if " " in key_str:
        parts = key_str.split()
        root = parts[0].strip()
        mode = parts[1].strip().lower() if len(parts) > 1 else "major"
        return _convert_root_and_mode(root, mode)

    key_lower = key_str.lower()
    if any(key_lower.endswith(mode) for mode in IGNORED_MODES):
        return None, None

    if key_lower.endswith("min"):
        return _minor_root_to_relative_major(key_str[:-3])

    if key_str.endswith("m") and not key_str.endswith(("maj", "dim")):
        return _minor_root_to_relative_major(key_str[:-1])

    if key_str.islower() and len(key_str) <= 2:
        return _minor_root_to_relative_major(key_str.capitalize())

    return _root_to_pc(key_str), "major"


def _convert_root_and_mode(root, mode):
    if mode in ("major", "maj"):
        return _root_to_pc(root), "major"
    if mode in ("minor", "min", "m"):
        return _minor_root_to_relative_major(root.rstrip("m").rstrip("M"))
    if any(ignored in mode for ignored in IGNORED_MODES):
        return None, None
    return _root_to_pc(root), "major"


def _minor_root_to_relative_major(root):
    pc = _root_to_pc(root)
    return (minor_to_relative_major(pc) if pc is not None else None), "minor"


def _root_to_pc(root):
    root = root.strip()
    if not root:
        return None
    root = root[0].upper() + root[1:].lower() if len(root) > 1 else root.upper()
    root = root.replace("bb", "b").replace("##", "#")
    return NOTE_TO_PC.get(root)


if __name__ == "__main__":
    tests = [
        ("C", 0, "major"),
        ("G", 7, "major"),
        ("F#", 6, "major"),
        ("Gb", 6, "major"),
        ("Bb", 10, "major"),
        ("Am", 0, "minor"),
        ("Dm", 5, "minor"),
        ("Em", 7, "minor"),
        ("Abm", 11, "minor"),
        ("Amin", 0, "minor"),
        ("Cmin", 3, "minor"),
        ("F:Major", 5, "major"),
        ("Gb:maj", 6, "major"),
        ("Eb:min", 6, "minor"),
        ("Am:min", 0, "minor"),
        ("C major", 0, "major"),
        ("A minor", 0, "minor"),
        ("keysig:1", 7, "major"),
        ("keysig:-1", 5, "major"),
        ("keysig:0", 0, "major"),
        ("Cmix", None, None),
        ("Ador", None, None),
        ("Bbdor", None, None),
    ]

    all_pass = True
    tonic_tests = [
        ("C", 0, "major"),
        ("G", 7, "major"),
        ("Am", 21, "minor"),
        ("Gm", 19, "minor"),
        ("Em", 16, "minor"),
    ]
    for key_str, exp_tonic, exp_mode in tonic_tests:
        tonic, mode = key_to_tonic_mode(key_str)
        ok = tonic == exp_tonic and mode == exp_mode
        all_pass = all_pass and ok
        print(f"{'OK' if ok else 'FAIL'} key_to_tonic_mode({key_str!r}) = ({tonic}, {mode!r}) expected ({exp_tonic}, {exp_mode!r})")

    for key_str, exp_key, exp_mode in tests:
        key, mode = key_to_number(key_str)
        ok = key == exp_key and mode == exp_mode
        all_pass = all_pass and ok
        status = "OK" if ok else "FAIL"
        print(
            f"{status} key_to_number({key_str!r}) = ({key}, {mode!r}) "
            f"expected ({exp_key}, {exp_mode!r})"
        )
    print("All tests passed!" if all_pass else "Some tests failed!")
