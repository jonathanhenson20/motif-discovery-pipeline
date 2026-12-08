"""
pop909_phrase_loader.py

Builds real annotated piece_dicts for pop909 from the mentor's
pop909_data.json (phrase-level melody + song-form letter labels), completely
independent of pop909cl_processed.jsonl / pop909_melody_midi -- those turned
out to still be genuinely polyphonic (melody+bridge entangled, confirmed by
failing to recover a known-correct phrase's exact pitch sequence via
top-voice/low-voice/derive_rank_voices), so no voice-separation is needed or
used here. pop909_data.json's "original_midi_melody" field is already a
single clean monophonic line per phrase.

Format notes (reverse-engineered and verified against the data, not from any
schema doc):
  - Each top-level entry is one SECTION of a song: "song_name": "s001_sec0",
    with a "phrases" list. A full song = all sections sharing the "sXXX"
    prefix, in "secN" numeric order (file order already matches this).
  - Each phrase's "song_name" is "sXXX_<index><letter(s)>", e.g. "s001_3A".
    The letter is a song-FORM label (i=intro, o=outro, uppercase/lowercase
    letters = recurring phrase types) -- verified real by exact match: in
    s001, phrases 1A/3A/4A and separately 2B/6B have byte-identical
    "original_midi_melody" sequences. Same letter does not always mean
    byte-identical (1A==4A exactly, but 3A shares only a prefix with 1A) --
    treat the letter as a motif/phrase-family label the same way URPattern's
    human-annotated motif labels work (analyst judgment of "same idea", not
    a guarantee of literal note-for-note identity).
  - "com_phrase_start" is 0 for all 11328 phrases in the file -- unused,
    do not rely on it.
  - "original_midi_melody": list of [pitch, duration] events. duration is in
    16th-note ticks (verified: durations sum to phrase_length*16 exactly,
    e.g. an 8-bar phrase sums to 128). pitch == 0 means REST of that
    duration (verified: rare ~2.3% of events, and s001_0i's intro phrase is
    a 60-tick rest followed by a 4-tick pickup figure -- exactly the shape
    of a real musical intro).

This module only builds piece_dicts + note_to_motif for pattern-recognition
evaluation. It does not touch, read, or affect the training data pipeline
(build_memmap.py / dataset.py / pop909cl_processed.jsonl).
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import json
import os
import re
from collections import defaultdict

POP909_DATA_PATH = _os.path.join(_P.DATA_ROOT, "pop909_data.json")
BEATS_PER_BAR = 4.0
TICKS_PER_BAR = 16.0
BEATS_PER_TICK = BEATS_PER_BAR / TICKS_PER_BAR  # 0.25

_PHRASE_NAME_RE = re.compile(r"^s\d+_(\d+)([A-Za-z]+)$")

_cache = None


def _load_and_index():
    global _cache
    if _cache is not None:
        return _cache
    with open(POP909_DATA_PATH) as f:
        data = json.load(f)
    by_song = defaultdict(dict)  # song_prefix -> {sec_num: section_dict}
    for sec in data:
        prefix, sec_num = sec["song_name"].split("_sec")
        by_song[prefix][int(sec_num)] = sec
    _cache = by_song
    return by_song


def list_song_prefixes():
    """All available song prefixes (e.g. 's001'), in file order."""
    return list(_load_and_index().keys())


def build_pop909_piece(song_prefix):
    """Return (piece_dict, note_to_motif, label_names) for one full song,
    reconstructed by concatenating its sections/phrases in order.

    piece_dict matches the schema load_piece()/load_unannotated_song()
    return -- synthetic 4.0-beat (4/4) measures throughout, since the source
    data has no real barline info beyond phrase_length. note_to_motif maps
    midi_idx -> [label_id] (same shape load_annotations() returns), ready
    for true_motif_runs/dominant_motif/plot_pattern_timeline unchanged.
    label_names maps label_id -> the original letter string, for titles/logging.
    """
    by_song = _load_and_index()
    if song_prefix not in by_song:
        raise ValueError(f"No pop909 song with prefix {song_prefix!r}")
    sections = by_song[song_prefix]

    label_to_id = {}
    label_names = {}
    flat_notes = []  # (abs_start_beat, dur_beat, pitch, label_id)
    cur_beat = 0.0
    for sec_num in sorted(sections.keys()):
        for ph in sections[sec_num]["phrases"]:
            m = _PHRASE_NAME_RE.match(ph["song_name"])
            letter = m.group(2) if m else "?"
            if letter not in label_to_id:
                label_to_id[letter] = len(label_to_id)
                label_names[label_to_id[letter]] = letter
            label_id = label_to_id[letter]

            local_beat = 0.0
            for pitch, dur_ticks in ph["original_midi_melody"]:
                dur_beat = dur_ticks * BEATS_PER_TICK
                if pitch != 0:
                    flat_notes.append((cur_beat + local_beat, dur_beat, pitch, label_id))
                local_beat += dur_beat
            cur_beat += ph["phrase_length"] * BEATS_PER_BAR

    total_beats = cur_beat
    n_measures = int(round(total_beats / BEATS_PER_BAR))

    measures = []
    note_to_motif = defaultdict(list)
    midi_idx = 0
    note_i = 0
    n_notes = len(flat_notes)
    for mnum in range(n_measures):
        m_start = mnum * BEATS_PER_BAR
        m_end = m_start + BEATS_PER_BAR
        m_notes = []
        while note_i < n_notes and flat_notes[note_i][0] < m_end:
            abs_start, dur_beat, pitch, label_id = flat_notes[note_i]
            m_notes.append({
                "start": round(abs_start - m_start, 6),
                "dur": dur_beat,
                "pitch": pitch,
                "part": 0,
                "drum": False,
                "midi_idx": midi_idx,
            })
            note_to_motif[midi_idx] = [label_id]
            midi_idx += 1
            note_i += 1
        measures.append({"start": m_start, "dur": BEATS_PER_BAR, "num": mnum + 1, "notes": m_notes})

    piece_dict = {"name": f"pop909_{song_prefix}", "measures": measures}
    return piece_dict, note_to_motif, label_names
