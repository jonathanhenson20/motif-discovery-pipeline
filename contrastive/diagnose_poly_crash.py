#!/usr/bin/env python3
"""Find the exact window(s) causing the IndexError crash in the
poly+diatonic training run (job 31487971): "index out of range in self" in
an nn.Embedding forward, inside graph_frontend's node adapters (pos/dur/
pitch -- see tismir's config.yaml). pos/dur are hard-clamped by _quantize
regardless of input, so this scans specifically for out-of-range PITCH
values and degenerate bar_beats (<=0 or NaN-producing) across every window
the exact same recipe would build, using the real ContrastiveGraphDataset
pipeline (not just the raw JSONL) so transform-produced pitches are
included too, not just raw ones.
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import sys
from pathlib import Path

RAMODEL = Path(_P.RAMODEL_DIR)
CONTRASTIVE = Path(__file__).parent
sys.path.insert(0, str(RAMODEL))
sys.path.insert(0, str(CONTRASTIVE))

from dataset import ContrastiveGraphDataset

JSONL_DIR = Path(_os.path.join(_P.DATA_ROOT, "processed_jsonl_files"))
POLYPHONIC_DATASETS = ["bachchorales", "barbershop", "cmad", "pop909_official_train", "urmp"]


def resolve_jsonl(ds):
    for suffix in ("_processed.jsonl", ".jsonl"):
        p = JSONL_DIR / f"{ds}{suffix}"
        if p.exists():
            return p
    return JSONL_DIR / f"{ds}_processed.jsonl"


def main():
    paths = [resolve_jsonl(ds) for ds in POLYPHONIC_DATASETS]
    ds = ContrastiveGraphDataset(
        paths,
        max_songs_per_dataset=40,
        window_unit="notes",
        n_notes_weights=(8.0, 16.5, 25.4, 12.1, 20.4, 6.6, 3.3, 2.0),
        note_pad_fraction=0.5,
        note_pad_mode="transform_crop",
        keep_all_voices=True,
        diatonic_only=True,
    )

    print(f"\nScanning {len(ds)} windows for out-of-range pitch / degenerate bar_beats...")
    n_bad_bar_beats = 0
    n_bad_pitch_raw = 0
    n_crash = 0
    n_bad_pitch_graph = 0
    for idx in range(len(ds)):
        pat, pad_notes, bar_beats, key_sig, song_id, core_parts = ds.windows[idx]
        if not (bar_beats > 0):
            n_bad_bar_beats += 1
            print(f"  [bar_beats] idx={idx} song_id={song_id} bar_beats={bar_beats}")
        bad_raw = [p for p, r, d in pat if not (0 <= p <= 127)]
        if bad_raw:
            n_bad_pitch_raw += 1
            print(f"  [raw pitch] idx={idx} song_id={song_id} bad_pitches={bad_raw}")

        try:
            anchor, pos, song_id2, dup_id = ds[idx]
        except Exception as e:
            n_crash += 1
            print(f"  [CRASH] idx={idx} song_id={song_id}: {type(e).__name__}: {e}")
            continue
        for name, data in (("anchor", anchor), ("pos", pos)):
            if data.num_nodes > 0:
                bad = ((data.pitch < 0) | (data.pitch > 256)).sum().item()
                if bad:
                    n_bad_pitch_graph += 1
                    print(f"  [graph pitch] idx={idx} song_id={song_id} view={name} "
                          f"n_bad={bad} pitch_range=[{int(data.pitch.min())},{int(data.pitch.max())}]")

    print(f"\nTOTAL: bad_bar_beats={n_bad_bar_beats}  bad_pitch_raw={n_bad_pitch_raw}  "
          f"crashes={n_crash}  bad_pitch_graph={n_bad_pitch_graph}  (of {len(ds)} windows)")


if __name__ == "__main__":
    main()
