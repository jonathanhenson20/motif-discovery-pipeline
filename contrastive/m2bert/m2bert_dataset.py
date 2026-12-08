"""
m2bert_dataset.py

Contrastive dataset for M2BERT (Wang & Su, ISMIR 2025) -- the CP-tokenized
ModernBERT baseline, evaluated (frozen) in baseline_m2bert.py at Occ=0.108.
This applies the SAME contrastive recipe already used for PatternGraph
(v24-v27: window extraction, the v27 augmentation pool, InfoNCE) to test
whether contrastive fine-tuning helps a completely different architecture,
or whether the "doesn't help fixed-window clustering" finding is specific
to PatternGraph.

Architecture gap this bridges: PatternGraph consumes a graph (pattern_to_data
in dataset.py); M2BERT consumes a CP (compound-word) TOKEN SEQUENCE via a
ModernBERT transformer. The window extraction and pitch/rhythm transform
functions in dataset.py operate on plain (pitch, onset, dur) tuples --
representation-agnostic, reused here unmodified. Only the "turn a window
into model input" step differs: instead of build_graph, this writes the
transformed window to a temp MIDI file (rhythm_transform.pattern_to_midi,
same renderer used for the augmentation-pool demos) and re-reads it through
M2BERT's own tokenizer (CP.extract_events_stretch_to_4_4) -- required
because that tokenizer reads real MIDI time-signature-change events via
miditoolkit, not a raw note list, so there is no way to skip the file
round-trip without reimplementing CP's bar/position binning from scratch.
"""
from __future__ import annotations
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()

import os
import sys
import tempfile
import random
import collections
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

# ---- patched for local use (see README.md at the bundle root, once bundled) ----
TRAIN_ROOT = os.environ.get("TRAIN_ROOT") or str(Path(__file__).resolve().parent)
_CODE_DIR = str(Path(TRAIN_ROOT) / "code") if (Path(TRAIN_ROOT) / "code").exists() else str(Path(__file__).resolve().parent)
M2BERT_DIR = os.environ.get("M2BERT_DIR") or _os.path.join(_P.BASELINES_DIR, "M2BERT-main")
for p in [_CODE_DIR, M2BERT_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)
# --------------------------------------------------------------------

import dataset as D                       # PatternGraph's dataset.py -- reused for windowing/transforms
import rhythm_transform as R              # pattern_to_midi

CP_DICT = os.environ.get("M2BERT_CP_DICT") or os.path.join(
    M2BERT_DIR, "data_creation/prepare_data/dict/CP.pkl")


def _load_cp():
    from data_creation.prepare_data.model import CP
    return CP(CP_DICT)


# ── window -> CP token sequence ─────────────────────────────────────────────

def window_to_cp_words(pat, cp, time_sig: str = "4/4") -> List[List[int]] | None:
    """(pitch, onset, dur) tuples -> list of [Bar, Position, Pitch, Duration]
    word-id lists, one per note, via a temp-MIDI round trip through M2BERT's
    own tokenizer (see module docstring for why this can't be done directly).
    Returns None if the window produces no CP events (e.g. cp.extract_events
    filters something out) or a note falls outside CP's known Pitch/Duration
    vocabulary (rare, but the CP dict was built from a fixed training corpus
    and doesn't necessarily cover every value our transforms can produce)."""
    if not pat:
        return None
    tmp = tempfile.NamedTemporaryFile(suffix=".mid", delete=False)
    tmp.close()
    try:
        R.pattern_to_midi(list(pat), tmp.name, time_sig=time_sig)
        ev = cp.extract_events_stretch_to_4_4(tmp.name)
    except Exception:
        return None
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass
    if not ev:
        return None
    try:
        words = [[cp.event2word[e.name]["{} {}".format(e.name, e.value)] for e in tup] for tup in ev]
    except KeyError:
        return None  # an event value isn't in the trained CP vocabulary
    if len(words) != len(pat):
        return None  # CP dropped/merged notes somewhere -- don't silently misalign corr_code
    return words


# ── dataset ──────────────────────────────────────────────────────────────────

class ContrastiveCPDataset(Dataset):
    """CP-token analog of dataset.ContrastiveGraphDataset. Reuses
    dataset.py's window extraction (extract_windows/extract_note_windows),
    the full v27 transform pool (TRANSFORMS/_random_transform), and the
    pa/ra jitter layers UNMODIFIED -- only __getitem__'s "turn a window into
    model input" step differs (CP words instead of a PyG graph). No
    pad_beats/padded-context support (M2BERT's own eval baseline doesn't use
    padded context either, and CP's bar-relative tokenization makes the
    padding-notes-with-a-core-mask trick from the graph pipeline meaningless
    here anyway -- CP events don't distinguish "core" vs "padding" tokens)."""

    def __init__(
        self,
        jsonl_paths: List[str | Path],
        chunk_bars: int = 1,
        stride_bars: int | None = None,
        max_rest_fraction: float = 0.5,
        max_songs_per_dataset: int | None = None,
        seed: int = 42,
        window_unit: str = "bars",
        n_notes_choices: Tuple[int, ...] = (3, 4, 5, 6, 7),
        time_sig: str = "4/4",
        time_min_beats: float = 1.0,
        time_max_bars: float = 3.0,
        time_min_notes: int = 2,
        time_max_rest_fraction: float = 0.5,
        keep_all_voices: bool = False,
        diatonic_only: bool = False,
    ):
        if window_unit not in ("bars", "notes", "time"):
            raise ValueError(f"window_unit must be 'bars', 'notes', or 'time', got {window_unit!r}")
        if stride_bars is None:
            stride_bars = chunk_bars
        self.time_sig = time_sig
        self.diatonic_only = diatonic_only
        self.epoch = 0
        self.transform_counts: collections.Counter = collections.Counter()
        self.cp = _load_cp()

        self.windows: List[Tuple] = []
        for ds_idx, path in enumerate(jsonl_paths):
            path = Path(path)
            if not path.exists():
                print(f"[warn] {path} not found, skipping")
                continue
            ds_name = path.stem.replace("_processed", "")
            if window_unit == "notes":
                wins = D.extract_note_windows(path, n_notes_choices=n_notes_choices,
                                              dataset_name=ds_name, max_songs=max_songs_per_dataset,
                                              seed=seed + ds_idx, keep_all_voices=keep_all_voices,
                                              diatonic_only=diatonic_only)
            elif window_unit == "time":
                wins = D.extract_time_windows(path, min_beats=time_min_beats,
                                              max_bars=time_max_bars, min_notes=time_min_notes,
                                              max_rest_fraction=time_max_rest_fraction,
                                              dataset_name=ds_name, max_songs=max_songs_per_dataset,
                                              seed=seed + ds_idx, keep_all_voices=keep_all_voices,
                                              diatonic_only=diatonic_only)
            else:
                wins = D.extract_windows(path, chunk_bars, stride_bars, max_rest_fraction,
                                         dataset_name=ds_name, max_songs=max_songs_per_dataset,
                                         keep_all_voices=keep_all_voices, diatonic_only=diatonic_only)
            self.windows.extend(wins)
            print(f"  {ds_name}: {len(wins)} windows")
        print(f"[m2bert dataset] total: {len(self.windows)} windows")

        # song_id-based negative exclusion only (no dup_id signature matching
        # here -- that machinery lives in ContrastiveGraphDataset and isn't
        # duplicated; same-song exclusion is the important half of it anyway).

    def __len__(self):
        return len(self.windows)

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __getitem__(self, idx: int):
        # dataset.py's extract_windows/extract_note_windows return a 6th
        # core_parts element since 2026-10-25 ("keep all tracks"); M2BERT/
        # MoEmb's own tokenizer doesn't take a voice/part feature at all, so
        # it's discarded here same as pad_notes' part already was.
        pat, pad_notes, bar_beats, key_sig, song_id, _core_parts = self.windows[idx]
        epoch_salt = self.epoch * 10_000_019

        anchor_pat = pat
        pos_pat, tname = D._random_transform(pat, key_sig, seed=idx + epoch_salt,
                                             counts=self.transform_counts, return_name=True,
                                             bar_beats=bar_beats, diatonic_only=self.diatonic_only)
        corr_code = 0
        if tname is not None and tname not in D.NO_CORR_TRANSFORMS and len(pos_pat) == len(pat):
            corr_code = 2 if tname == "r" else 1

        jseed = idx * 7 + epoch_salt
        if random.Random(jseed + 3).random() < 0.5:
            pos_pat = D._pitch_jitter_layer(pos_pat, seed=jseed + 5)
        if random.Random(jseed + 11).random() < 0.5:
            pos_pat = D._rhythm_jitter_layer(pos_pat, seed=jseed + 13)

        a_words = window_to_cp_words(anchor_pat, self.cp, self.time_sig)
        p_words = window_to_cp_words(pos_pat, self.cp, self.time_sig)
        if a_words is None or p_words is None:
            # fall back to identity/identity rather than crash mid-epoch on a
            # rare CP-tokenization miss -- corr_code=0 since we no longer know
            # the true correspondence for whatever we just substituted.
            a_words = window_to_cp_words(pat, self.cp, self.time_sig) or [self.cp.pad_word]
            p_words = list(a_words)
            corr_code = 1  # identity/identity IS a valid correspondence

        return a_words, p_words, song_id, corr_code


def contrastive_cp_collate(batch):
    """Pads anchor/positive word sequences to this BATCH's own max length
    (not M2BERT's fixed 1024 -- windows are tiny, dynamic padding avoids
    forcing 3-20 real tokens through a mostly-padding 1024-length sequence
    the way the frozen eval baseline does), and builds a real attention
    mask -- MidiModernBERT.forward accepts one but baseline_m2bert.py never
    passes it, relying on discarding the padded tail instead. With much
    shorter, more heavily-padded-by-RATIO batches here, masking matters more."""
    anchors, positives, song_ids, corr_codes = zip(*batch)

    def pad_stack(seqs):
        maxlen = max(len(s) for s in seqs)
        ids = torch.zeros(len(seqs), maxlen, 4, dtype=torch.long)
        mask = torch.zeros(len(seqs), maxlen, dtype=torch.long)
        for i, s in enumerate(seqs):
            n = len(s)
            ids[i, :n] = torch.tensor(s, dtype=torch.long)
            mask[i, :n] = 1
            # leave ids[i, n:] as zeros -- masked out, never attended to or pooled
        return ids, mask

    a_ids, a_mask = pad_stack(anchors)
    p_ids, p_mask = pad_stack(positives)
    corr = torch.tensor(corr_codes, dtype=torch.long)
    return (a_ids, a_mask), (p_ids, p_mask), list(song_ids), corr
