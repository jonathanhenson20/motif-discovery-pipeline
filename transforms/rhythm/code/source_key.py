#!/usr/bin/env python3
"""Recover the authoritative notated key + mode from dataset SOURCE files.

Why this exists
---------------
``build_dataset.py`` derives each measure's key signature from a
``music21 -> MIDI -> miditoolkit`` round-trip. A MIDI key-signature meta event
only reliably carries the sharp/flat *count*; the major/minor bit is dropped in
this conversion, so every key collapses to its relative MAJOR. As a result the
processed barlow / essen / nottingham datasets are 100% "major" even though
their sources contain hundreds of minor pieces.

These helpers read the key directly from the source, where mode is explicit:

  * essen (``.krn``) / barlow (``.thm``)  -- Humdrum key interpretation, e.g.
    ``*D:`` (D major) or ``*a:`` (A minor). Mode is encoded by LETTER CASE:
    uppercase = major, lowercase = minor.

  * nottingham (``.mid``)  -- no usable mode in the MIDI. Recovered from the
    original ABC ``K:`` field (e.g. ``K:Em``). Each melody stem is
    ``<collection><tune-index>`` (e.g. ``ashover10``) which maps to tune
    ``X:10`` in ``ABC_original/ashover.abc``.

Every helper returns a *clean* key string (``"D"``, ``"Am"``, ``"Ebm"``) that
``key_utils.key_to_number`` understands. We never hand raw Humdrum tokens to
``key_to_number`` because it ignores root case and would mis-read ``a:`` (A
minor) as A major.
"""

from __future__ import annotations
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()

import re
from pathlib import Path
from typing import Dict, List, Optional

DATASET_ROOT = Path(_os.path.join(_P.CONNOR_SCRATCH, "Dataset"))

ESSEN_DIR = DATASET_ROOT / "essen"
BARLOW_DIR = DATASET_ROOT / "barlow"
NOTTINGHAM_DIR = (
    DATASET_ROOT / "nottingham-dataset-master" / "nottingham-dataset-master"
)
NOTTINGHAM_MIDI_DIR = NOTTINGHAM_DIR / "MIDI" / "melody"
NOTTINGHAM_ABC_DIR = NOTTINGHAM_DIR / "ABC_original"

# A Humdrum key interpretation: '*' root accidentals ':'  e.g. *D:  *a:  *e-:  *F#:
_HUMDRUM_KEY_RE = re.compile(r"^\*([A-Ga-g])([#b-]*):$")


def humdrum_token_to_keystr(token: str) -> Optional[str]:
    """Convert a Humdrum key interpretation token to a clean key string.

    ``*D:`` -> ``"D"`` (major), ``*a:`` -> ``"Am"`` (minor),
    ``*e-:`` -> ``"Ebm"`` (E-flat minor), ``*F#:`` -> ``"F#"``.
    Returns None if the token is not a key interpretation.
    """
    m = _HUMDRUM_KEY_RE.match(token.strip())
    if not m:
        return None
    letter, accidentals = m.group(1), m.group(2)
    root = letter.upper() + accidentals.replace("-", "b")
    is_major = letter.isupper()
    return root if is_major else root + "m"


def humdrum_key_string(path: Path) -> Optional[str]:
    """Return the first key interpretation in a Humdrum (.krn/.thm) file.

    Scans line by line (and across tab-separated spines) for the first token
    matching a key interpretation. Returns a clean key string or None.
    """
    try:
        with path.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line or line.startswith("!"):
                    continue
                for field in line.split("\t"):
                    keystr = humdrum_token_to_keystr(field)
                    if keystr is not None:
                        return keystr
    except OSError:
        return None
    return None


def build_humdrum_map(root_dir: Path, ext: str) -> Dict[str, Optional[str]]:
    """stem -> clean key string for every source file under ``root_dir``.

    Mirrors ``build_dataset.py`` iteration (``sorted(rglob)``) and keeps the
    LAST occurrence per stem, matching the build's last-writer-wins behavior
    when duplicate stems exist across subdirectories.
    """
    mapping: Dict[str, Optional[str]] = {}
    for path in sorted(root_dir.rglob(f"*{ext}")):
        mapping[path.stem] = humdrum_key_string(path)
    return mapping


# ---------------------------------------------------------------------------
# Nottingham (ABC)
# ---------------------------------------------------------------------------

_ABC_X_RE = re.compile(r"^X:\s*(\d+)\s*$")
_ABC_K_RE = re.compile(r"^K:\s*(.+?)\s*$")
_STEM_RE = re.compile(r"^(.+?)(\d+)$")


def _abc_first_keys(abc_path: Path) -> Dict[int, str]:
    """Parse an ABC collection -> {tune_index: first K: value}."""
    keys: Dict[int, str] = {}
    cur_idx: Optional[int] = None
    try:
        with abc_path.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.rstrip("\n")
                mx = _ABC_X_RE.match(line)
                if mx:
                    cur_idx = int(mx.group(1))
                    continue
                mk = _ABC_K_RE.match(line)
                if mk and cur_idx is not None and cur_idx not in keys:
                    value = mk.group(1).split("%", 1)[0].strip()
                    if value:
                        keys[cur_idx] = value
    except OSError:
        pass
    return keys


def build_nottingham_map(stems: List[str]) -> Dict[str, Optional[str]]:
    """melody stem -> clean key string, using the original ABC K: fields."""
    cache: Dict[str, Dict[int, str]] = {}
    mapping: Dict[str, Optional[str]] = {}
    for stem in stems:
        m = _STEM_RE.match(stem)
        if not m:
            mapping[stem] = None
            continue
        collection, idx = m.group(1), int(m.group(2))
        if collection not in cache:
            abc_path = NOTTINGHAM_ABC_DIR / f"{collection}.abc"
            cache[collection] = _abc_first_keys(abc_path) if abc_path.exists() else {}
        mapping[stem] = cache[collection].get(idx)
    return mapping


def build_source_key_map(dataset: str, stems: List[str]) -> Dict[str, Optional[str]]:
    """stem -> clean key string for the given dataset and processed stems."""
    if dataset == "essen":
        full = build_humdrum_map(ESSEN_DIR, ".krn")
        return {stem: full.get(stem) for stem in stems}
    if dataset == "barlow":
        full = build_humdrum_map(BARLOW_DIR, ".thm")
        return {stem: full.get(stem) for stem in stems}
    if dataset == "nottingham":
        return build_nottingham_map(stems)
    raise ValueError(f"unsupported dataset: {dataset}")


if __name__ == "__main__":
    # quick smoke test of the token converter
    cases = {
        "*D:": "D", "*a:": "Am", "*e-:": "Ebm", "*F#:": "F#",
        "*c#:": "C#m", "*A-:": "Ab", "**kern": None, "*M2/4": None,
    }
    ok = True
    for tok, exp in cases.items():
        got = humdrum_token_to_keystr(tok)
        flag = "OK" if got == exp else "FAIL"
        if got != exp:
            ok = False
        print(f"{flag} {tok!r} -> {got!r} (expected {exp!r})")
    print("all passed" if ok else "FAILURES")
