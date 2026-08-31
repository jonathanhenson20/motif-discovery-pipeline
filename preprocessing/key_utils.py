"""
key_utils.py

Utility functions for converting key signature strings to:
    - key_signature: int 0-23
        0-11  = major (tonic pitch class)
        12-23 = minor (tonic pitch class + 12, uses harmonic minor in pa_tt)
    - mode: "major", "minor", or None (for unsupported modes)

e.g. C major -> key_signature=0,  mode="major"
     A minor -> key_signature=21, mode="minor"  (tonic A=9, 9+12=21)
     D minor -> key_signature=14, mode="minor"  (tonic D=2, 2+12=14)
"""

NOTE_TO_PC = {
    "C": 0, "C#": 1, "Db": 1,
    "D": 2, "D#": 3, "Eb": 3,
    "E": 4,
    "F": 5, "F#": 6, "Gb": 6,
    "G": 7, "G#": 8, "Ab": 8,
    "A": 9, "A#": 10, "Bb": 10,
    "B": 11,
}

IGNORED_MODES = {"dor", "mix", "phr", "lyd", "loc", "dorian", "mixolydian",
                 "phrygian", "lydian", "locrian"}

# Circle of fifths: sharps (+) or flats (-) -> major key pitch class
SHARPS_TO_KEY = {
    0: 0, 1: 7, 2: 2, 3: 9, 4: 4, 5: 11, 6: 6, 7: 1,
    -1: 5, -2: 10, -3: 3, -4: 8, -5: 1, -6: 6, -7: 11,
}


def key_to_number(key_str):
    """
    Convert a key signature string to (key_signature, mode).

    Returns:
        (int, str)  e.g. (0, "major"), (21, "minor"), (None, None)

    key_signature encoding: 0-11 = major tonic, 12-23 = minor tonic + 12.
    So Am (tonic A=9) -> (21, "minor"); C major -> (0, "major").

    Handles formats:
        "C", "G", "F#"          -> major
        "Am", "Dm", "Gbm"       -> minor
        "Amin", "Cmin"          -> minor
        "F:Major", "Gb:maj"     -> major colon format
        "Eb:min", "Am:min"      -> minor colon format
        "C major", "A minor"    -> space-separated
        "keysig:1"              -> BachChorale sharps/flats (major only)
        lowercase "a"           -> minor in ABC notation
        "Ador", "Cmix"          -> unsupported mode -> (None, None)
    """
    if key_str is None:
        return None, None

    key_str = str(key_str).strip()
    if not key_str:
        return None, None

    # --- BachChorale keysig format: "keysig:N" ---
    if key_str.startswith("keysig:"):
        try:
            sharps = int(key_str.split(":")[1])
            pc = SHARPS_TO_KEY.get(sharps)
            return pc, "major"
        except:
            return None, None

    # --- colon format: "F:Major", "Gb:maj", "Am:min" ---
    if ":" in key_str:
        parts = key_str.split(":")
        root = parts[0].strip()
        mode = parts[1].strip().lower()
        if mode in ("major", "maj"):
            return _root_to_pc(root), "major"
        elif mode in ("minor", "min", "m"):
            root = root.rstrip("m").rstrip("M")
            pc = _root_to_pc(root)
            return (pc + 12 if pc is not None else None), "minor"
        elif any(m in mode for m in IGNORED_MODES):
            return None, None
        else:
            return _root_to_pc(root), "major"

    # --- space format: "C major", "A minor" ---
    if " " in key_str:
        parts = key_str.split()
        root = parts[0].strip()
        mode = parts[1].strip().lower() if len(parts) > 1 else "major"
        if mode in ("major", "maj"):
            return _root_to_pc(root), "major"
        elif mode in ("minor", "min"):
            pc = _root_to_pc(root)
            return (pc + 12 if pc is not None else None), "minor"
        elif any(m in mode for m in IGNORED_MODES):
            return None, None
        else:
            return _root_to_pc(root), "major"

    # --- check ignored modes ---
    key_lower = key_str.lower()
    if any(key_lower.endswith(m) for m in IGNORED_MODES):
        return None, None

    # --- ends with "min" = minor ---
    if key_lower.endswith("min"):
        root = key_str[:-3]
        pc = _root_to_pc(root)
        return (pc + 12 if pc is not None else None), "minor"

    # --- ends with 'm' = minor (but not 'maj', 'dim') ---
    if key_str.endswith("m") and not key_str.endswith("maj") and not key_str.endswith("dim"):
        root = key_str[:-1]
        pc = _root_to_pc(root)
        return (pc + 12 if pc is not None else None), "minor"

    # --- fully lowercase = minor in ABC notation (e.g. "a" = Am) ---
    if key_str.islower() and len(key_str) <= 2:
        pc = _root_to_pc(key_str.capitalize())
        return (pc + 12 if pc is not None else None), "minor"

    # --- default: treat as major ---
    return _root_to_pc(key_str.strip()), "major"


def _root_to_pc(root):
    """Convert a root note string to pitch class (0-11)."""
    root = root.strip()
    if not root:
        return None
    root = root[0].upper() + root[1:].lower() if len(root) > 1 else root.upper()
    root = root.replace("bb", "b").replace("##", "#")
    return NOTE_TO_PC.get(root)


if __name__ == "__main__":
    tests = [
        # major keys: 0-11 (tonic pitch class)
        ("C",        0,  "major"),
        ("G",        7,  "major"),
        ("F#",       6,  "major"),
        ("Gb",       6,  "major"),
        ("Bb",       10, "major"),
        # minor keys: 12-23 (tonic + 12)
        ("Am",       21, "minor"),   # A=9,  9+12=21
        ("Dm",       14, "minor"),   # D=2,  2+12=14
        ("Em",       16, "minor"),   # E=4,  4+12=16
        ("Abm",      20, "minor"),   # Ab=8, 8+12=20
        ("Amin",     21, "minor"),
        ("Cmin",     12, "minor"),   # C=0,  0+12=12
        # colon format
        ("F:Major",  5,  "major"),
        ("Gb:maj",   6,  "major"),
        ("Eb:min",   15, "minor"),   # Eb=3, 3+12=15
        ("Am:min",   21, "minor"),
        # space format
        ("C major",  0,  "major"),
        ("A minor",  21, "minor"),
        # keysig format
        ("keysig:1", 7,  "major"),
        ("keysig:-1",5,  "major"),
        ("keysig:0", 0,  "major"),
        # ignored modes
        ("Cmix",  None, None),
        ("Ador",  None, None),
        ("Bbdor", None, None),
    ]
    print("Key conversion tests:")
    all_pass = True
    for key_str, exp_key, exp_mode in tests:
        key, mode = key_to_number(key_str)
        ok = key == exp_key and mode == exp_mode
        status = "OK" if ok else "FAIL"
        if not ok:
            all_pass = False
        print(f"  {status} key_to_number({key_str!r}) = ({key}, {mode!r}) expected ({exp_key}, {exp_mode!r})")
    print("\nAll tests passed!" if all_pass else "\nSome tests failed!")
