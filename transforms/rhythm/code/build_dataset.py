#!/usr/bin/env python3
"""Preprocess datasets into full MIDI, melody MIDI, and JSONL.

Unified flow (per dataset, dataset-specific internals):

    source  ->  midi/<dataset>/<stem>.mid       (full conversion, all tracks)
             ->  melody_midi/<dataset>/<stem>.mid (melody track only)
             ->  jsonl/<dataset>.jsonl            (one line per piece)
             ->  melody_midi/<dataset>/full.json

Key encoding: ``key_signature`` 0-23 (major tonic 0-11, minor tonic 12-23) plus
``mode`` string. Keys are read from SOURCE notation (Humdrum / ABC), never from
MIDI meta events.

JSONL stores pitch / start / dur as beat floats from the melody MIDI. No 1/12
quantization here; PatternGraph quantizes at graph-build time (q_pos=12).

Usage:
    python build_dataset.py --source nottingham
    python build_dataset.py --source all
    python build_dataset.py --source essen --limit 5
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import miditoolkit
import numpy as np
from music21 import converter, meter

from key_utils import key_to_tonic_mode
from source_key import humdrum_key_string, build_nottingham_map

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent.parent
DATASET_ROOT = Path("/scratch/clabian2/Dataset")

ESSEN_DIR = DATASET_ROOT / "essen"
BARLOW_DIR = DATASET_ROOT / "barlow"
COCOPOPS_DIR = DATASET_ROOT / "CoCoPops-main"
NOTTINGHAM_ROOT = (
    DATASET_ROOT / "nottingham-dataset-master" / "nottingham-dataset-master"
)
NOTTINGHAM_FULL_MIDI = NOTTINGHAM_ROOT / "MIDI"

ALL_DATASETS = ("cocopops", "essen", "nottingham")

MIN_NOTE_DUR = 1e-6  # beats; avoid zero-length JSONL notes


# ---------------------------------------------------------------------------
# CoCoPops: extract *VRlead kern spine from multi-spine .hum
# ---------------------------------------------------------------------------

def extract_vrlead_spine(hum_path: Path, tmp_krn_path: str) -> bool:
    col_idx = None
    kern_col_idxs: List[int] = []
    with hum_path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("!"):
                continue
            fields = line.split("\t")
            if any(fld.startswith("**") for fld in fields):
                kern_col_idxs = [i for i, fld in enumerate(fields) if fld == "**kern"]
            elif "*VRlead" in fields:
                idx = fields.index("*VRlead")
                if idx in kern_col_idxs:
                    col_idx = idx
                    break
    if col_idx is None:
        return False

    def is_key_interpretation(field: str) -> bool:
        return field.startswith("*k[") or re.fullmatch(r"\*[A-Ga-g][#-]*:", field) is not None

    lines_out: List[str] = []
    with hum_path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            if line.startswith("!!!") or line.startswith("!!"):
                lines_out.append(line)
                continue
            fields = line.split("\t")
            field = fields[col_idx] if col_idx < len(fields) else "."
            if field == "*":
                for fld in fields:
                    if is_key_interpretation(fld):
                        field = fld
                        break
            lines_out.append(field)
    Path(tmp_krn_path).write_text("\n".join(lines_out) + "\n", encoding="utf-8")
    return True


# ---------------------------------------------------------------------------
# MIDI helpers
# ---------------------------------------------------------------------------

def _time_sig_from_score(score) -> Tuple[int, int]:
    try:
        tss = list(score.recurse().getElementsByClass(meter.TimeSignature))
        if tss:
            return int(tss[0].numerator), int(tss[0].denominator)
    except Exception:
        pass
    return 4, 4


def score_to_midi(score, out_path: Path, *, drop_grace: bool = False) -> None:
    """Write a music21 score to MIDI via miditoolkit (grace-safe).

    Preserves legato: note durations are taken as-is from the score; we do not
    clamp overlaps. Grace notes are optionally dropped (CoCoPops).
    """
    proc = score
    try:
        proc = proc.stripTies(inPlace=False)
    except Exception:
        pass
    part = proc.parts[0] if getattr(proc, "parts", None) and len(proc.parts) else proc
    ts = _time_sig_from_score(proc)
    tpb = 480
    midi = miditoolkit.MidiFile(ticks_per_beat=tpb)
    midi.tempo_changes = [miditoolkit.TempoChange(120, 0)]
    midi.time_signature_changes = [miditoolkit.TimeSignature(ts[0], ts[1], 0)]
    inst = miditoolkit.Instrument(program=0, is_drum=False, name="Melody")
    events: List[Tuple[float, float, int]] = []
    for el in part.flatten().notes:
        dur = float(el.duration.quarterLength)
        if drop_grace and (getattr(el.duration, "isGrace", False) or dur <= 0):
            continue
        pitch = max(p.midi for p in el.pitches) if el.isChord else el.pitch.midi
        onset = float(el.offset)
        events.append((onset, max(dur, MIN_NOTE_DUR), int(pitch)))
    if not events:
        raise ValueError("no notes to write")
    base = min(o for o, _, _ in events)
    for onset, dur, pitch in sorted(events, key=lambda x: (x[0], x[2])):
        st = int(round((onset - base) * tpb))
        en = int(round((onset - base + dur) * tpb))
        inst.notes.append(
            miditoolkit.Note(velocity=80, pitch=pitch, start=max(st, 0), end=max(en, st + 1))
        )
    midi.instruments = [inst]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    midi.dump(str(out_path))


def music21_write_midi(score, out_path: Path) -> None:
    """Try music21's MIDI writer; fall back to score_to_midi on failure."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        score.write("midi", tmp_path)
        shutil.copy2(tmp_path, out_path)
    except Exception:
        score_to_midi(score, out_path, drop_grace=False)
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def extract_midi_track(full_path: Path, out_path: Path, track_idx: int = 0) -> None:
    """Copy one instrument track from a multi-track MIDI to a new file."""
    m = miditoolkit.MidiFile(str(full_path))
    if track_idx >= len(m.instruments):
        raise IndexError(f"track {track_idx} not in {full_path.name} ({len(m.instruments)} tracks)")
    out = miditoolkit.MidiFile(ticks_per_beat=m.ticks_per_beat)
    out.tempo_changes = list(m.tempo_changes)
    out.time_signature_changes = list(m.time_signature_changes)
    out.key_signature_changes = list(m.key_signature_changes)
    out.instruments = [m.instruments[track_idx]]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.dump(str(out_path))


def melody_midi_to_measures(mel_path: Path, key_sig: Optional[int], mode: Optional[str]) -> List[dict]:
    """Build per-measure JSONL dicts from a melody MIDI (miditoolkit)."""
    midi_obj = miditoolkit.MidiFile(str(mel_path))
    tpb = midi_obj.ticks_per_beat
    max_tick = midi_obj.max_tick
    time_sigs = midi_obj.time_signature_changes
    if not time_sigs:
        raise ValueError(f"no time signatures in {mel_path}")

    bins: List[int] = []
    for i, ts in enumerate(time_sigs):
        end = max_tick if i == len(time_sigs) - 1 else time_sigs[i + 1].time
        measure_length = int(ts.numerator / ts.denominator * 4 * tpb)
        bins.extend(np.arange(ts.time, end, measure_length, dtype=int).tolist())
    bins.append(bins[-1] + measure_length)

    measures = []
    for i, (start, end) in enumerate(zip(bins[:-1], bins[1:])):
        measures.append({
            "start": round(start / tpb, 6),
            "dur": round((end - start) / tpb, 6),
            "num": i + 1,
            "notes": [],
            "key_signature": key_sig,
            "mode": mode,
        })

    midi_idx = 0
    for p_idx, inst in enumerate(midi_obj.instruments):
        if inst.is_drum:
            continue
        for note in inst.notes:
            mnum = int(np.digitize(note.start, bins, right=False))
            if mnum < 1 or mnum > len(measures):
                continue
            cur_m = measures[mnum - 1]
            start_in_bar = round(note.start / tpb - cur_m["start"], 6)
            dur = round((note.end - note.start) / tpb, 6)
            if dur <= 0:
                dur = MIN_NOTE_DUR
            cur_m["notes"].append({
                "start": start_in_bar,
                "dur": dur,
                "pitch": int(note.pitch + 127 if inst.is_drum else note.pitch),
                "part": p_idx,
                "drum": bool(inst.is_drum),
                "midi_idx": midi_idx,
            })
            midi_idx += 1

    return [m for m in measures if m["notes"]]


# ---------------------------------------------------------------------------
# Per-dataset builders  (each: full MIDI -> melody MIDI -> measures)
# ---------------------------------------------------------------------------

def _disambiguate(stem: str, used: Dict[str, int]) -> str:
    if stem in used:
        used[stem] += 1
        return f"{stem}__{used[stem]}"
    used[stem] = 0
    return stem


def build_essen_piece(
    krn: Path, out_stem: str, midi_dir: Path, mel_dir: Path
) -> Tuple[List[dict], Optional[int], Optional[str]]:
    score = converter.parse(str(krn))
    key_sig, mode = key_to_tonic_mode(humdrum_key_string(krn))
    full_path = midi_dir / f"{out_stem}.mid"
    mel_path = mel_dir / f"{out_stem}.mid"
    music21_write_midi(score, full_path)
    shutil.copy2(full_path, mel_path)
    measures = melody_midi_to_measures(mel_path, key_sig, mode)
    return measures, key_sig, mode


def build_barlow_piece(
    thm: Path, out_stem: str, midi_dir: Path, mel_dir: Path
) -> Tuple[List[dict], Optional[int], Optional[str]]:
    score = converter.parse(str(thm), format="humdrum")
    key_sig, mode = key_to_tonic_mode(humdrum_key_string(thm))
    full_path = midi_dir / f"{out_stem}.mid"
    mel_path = mel_dir / f"{out_stem}.mid"
    music21_write_midi(score, full_path)
    shutil.copy2(full_path, mel_path)
    measures = melody_midi_to_measures(mel_path, key_sig, mode)
    return measures, key_sig, mode


def build_cocopops_piece(
    hum: Path, out_stem: str, midi_dir: Path, mel_dir: Path
) -> Optional[Tuple[List[dict], Optional[int], Optional[str]]]:
    tmp = tempfile.NamedTemporaryFile(suffix=".krn", delete=False, mode="w")
    tmp.close()
    try:
        if not extract_vrlead_spine(hum, tmp.name):
            return None
        score = converter.parse(tmp.name, format="humdrum")
        key_sig, mode = key_to_tonic_mode(humdrum_key_string(Path(tmp.name)))
    finally:
        Path(tmp.name).unlink(missing_ok=True)

    stem = hum.stem
    full_path = midi_dir / f"{out_stem}.mid"
    mel_path = mel_dir / f"{out_stem}.mid"
    score_to_midi(score, full_path, drop_grace=True)
    shutil.copy2(full_path, mel_path)
    measures = melody_midi_to_measures(mel_path, key_sig, mode)
    return measures, key_sig, mode


def build_nottingham_piece(
    full_src: Path, out_stem: str, midi_dir: Path, mel_dir: Path, key_str: Optional[str]
) -> Tuple[List[dict], Optional[int], Optional[str]]:
    key_sig, mode = key_to_tonic_mode(key_str)
    full_path = midi_dir / f"{out_stem}.mid"
    mel_path = mel_dir / f"{out_stem}.mid"
    shutil.copy2(full_src, full_path)
    extract_midi_track(full_path, mel_path, track_idx=0)
    measures = melody_midi_to_measures(mel_path, key_sig, mode)
    return measures, key_sig, mode


def iter_essen(limit: Optional[int] = None):
    paths = sorted(ESSEN_DIR.rglob("*.krn"))
    if limit:
        paths = paths[:limit]
    for p in paths:
        yield p


def iter_barlow(limit: Optional[int] = None):
    paths = sorted(BARLOW_DIR.rglob("*.thm"))
    if limit:
        paths = paths[:limit]
    for p in paths:
        yield p


def iter_cocopops(limit: Optional[int] = None):
    paths = [p for p in sorted(COCOPOPS_DIR.rglob("*.hum")) if "Resources" not in p.parts]
    if limit:
        paths = paths[:limit]
    for p in paths:
        yield p


def iter_nottingham(limit: Optional[int] = None):
    paths = sorted(NOTTINGHAM_FULL_MIDI.glob("*.mid"))
    if limit:
        paths = paths[:limit]
    return paths, build_nottingham_map([p.stem for p in paths])


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def process_dataset(dataset: str, limit: Optional[int] = None) -> dict:
    midi_dir = BASE / "midi" / dataset
    mel_dir = BASE / "melody_midi" / dataset
    midi_dir.mkdir(parents=True, exist_ok=True)
    mel_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = BASE / "jsonl" / f"{dataset}.jsonl"
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    used: Dict[str, int] = {}
    midi_files: List[str] = []
    stats = {"pieces": 0, "skipped_empty": 0, "skipped_error": 0,
             "no_key": 0, "major": 0, "minor": 0}

    def write_piece(out_stem, measures, key_sig, mode, fout):
        nonlocal stats
        if not measures:
            stats["skipped_empty"] += 1
            return
        midi_files.append(f"{out_stem}.mid")
        song = {
            "metadata": {
                "dataset": dataset,
                "piece_name": out_stem,
                "key_signature": key_sig,
                "mode": mode,
            },
            "measures": measures,
        }
        fout.write(json.dumps(song) + "\n")
        stats["pieces"] += 1
        if key_sig is None:
            stats["no_key"] += 1
        elif mode == "minor":
            stats["minor"] += 1
        else:
            stats["major"] += 1

    with jsonl_path.open("w") as fout:
        if dataset == "essen":
            for krn in iter_essen(limit):
                try:
                    out_stem = _disambiguate(krn.stem, used)
                    measures, key_sig, mode = build_essen_piece(krn, out_stem, midi_dir, mel_dir)
                    write_piece(out_stem, measures, key_sig, mode, fout)
                except Exception as e:
                    stats["skipped_error"] += 1
                    print(f"  ERROR {krn.name}: {e}")

        elif dataset == "barlow":
            for thm in iter_barlow(limit):
                try:
                    out_stem = _disambiguate(thm.stem, used)
                    measures, key_sig, mode = build_barlow_piece(thm, out_stem, midi_dir, mel_dir)
                    write_piece(out_stem, measures, key_sig, mode, fout)
                except Exception as e:
                    stats["skipped_error"] += 1
                    print(f"  ERROR {thm.name}: {e}")

        elif dataset == "cocopops":
            for hum in iter_cocopops(limit):
                try:
                    out_stem = _disambiguate(hum.stem, used)
                    result = build_cocopops_piece(hum, out_stem, midi_dir, mel_dir)
                    if result is None:
                        continue
                    measures, key_sig, mode = result
                    write_piece(out_stem, measures, key_sig, mode, fout)
                except Exception as e:
                    stats["skipped_error"] += 1
                    print(f"  ERROR {hum.name}: {e}")

        elif dataset == "nottingham":
            paths, key_map = iter_nottingham(limit)
            for full_src in paths:
                try:
                    out_stem = _disambiguate(full_src.stem, used)
                    measures, key_sig, mode = build_nottingham_piece(
                        full_src, out_stem, midi_dir, mel_dir, key_map.get(full_src.stem)
                    )
                    write_piece(out_stem, measures, key_sig, mode, fout)
                except Exception as e:
                    stats["skipped_error"] += 1
                    print(f"  ERROR {full_src.name}: {e}")

    with (mel_dir / "full.json").open("w") as f:
        json.dump(sorted(midi_files), f, indent=2)

    print(
        f"[{dataset}] pieces={stats['pieces']} major={stats['major']} minor={stats['minor']} "
        f"no_key={stats['no_key']} empty={stats['skipped_empty']} errors={stats['skipped_error']}"
    )
    print(f"          midi/      -> {midi_dir}")
    print(f"          melody_midi/ -> {mel_dir}")
    print(f"          jsonl      -> {jsonl_path}")
    return stats


def main():
    parser = argparse.ArgumentParser(description="Build midi + melody_midi + jsonl per dataset")
    parser.add_argument("--source", required=True, choices=[*ALL_DATASETS, "all"])
    parser.add_argument("--limit", type=int, default=None, help="process at most N pieces (testing)")
    args = parser.parse_args()
    datasets = ALL_DATASETS if args.source == "all" else (args.source,)
    for ds in datasets:
        process_dataset(ds, limit=args.limit)


if __name__ == "__main__":
    main()
