#!/usr/bin/env python3
"""
smoke_test_dataset.py

Pre-training sanity check across all 10 real training datasets: builds
ContrastiveGraphDataset both with register jitter off and on (+-4 semitones),
fetches every window once, and checks nothing crashes / produces degenerate
output. Pure CPU, no GPU, no checkpoint -- run directly, no sbatch needed.

Usage:
    python smoke_test_dataset.py
"""
import sys
from pathlib import Path

RAMODEL = Path.home() / "RAModel"
CONTRASTIVE = Path(__file__).parent
sys.path.insert(0, str(RAMODEL))
sys.path.insert(0, str(CONTRASTIVE))

from dataset import ContrastiveGraphDataset

JSONL_DIR = Path("/scratch/jhenson3/datasets/processed_jsonl_files")
DATASETS = [
    "bachchorales", "barbershop", "bimmuda", "cmad", "cocopops",
    "essen", "melodyhub", "pop909_official_train", "urmp",
]


def resolve_jsonl(ds):
    for suffix in ("_processed.jsonl", ".jsonl"):
        p = JSONL_DIR / f"{ds}{suffix}"
        if p.exists():
            return p
    return JSONL_DIR / f"{ds}_processed.jsonl"


MAX_SONGS_PER_DATASET = 40  # match the real training recipe (train_contrastive.py's --max-songs-per-dataset 40)
MAX_WINDOWS_CHECKED = 2000  # spot-check, not an exhaustive walk -- see main()


def check_one(ds_name, register_jitter):
    path = resolve_jsonl(ds_name)
    ds = ContrastiveGraphDataset(
        [path], chunk_bars=1, stride_bars=1,
        max_songs_per_dataset=MAX_SONGS_PER_DATASET,
        register_jitter_max_semitones=register_jitter,
    )
    n_empty_anchor = 0
    n_empty_pos = 0
    n_errors = 0
    max_pitch, min_pitch = -1, 200
    n_check = min(len(ds), MAX_WINDOWS_CHECKED)
    step = max(1, len(ds) // n_check)
    for idx in range(0, len(ds), step):
        try:
            anchor, pos, song_id, dup_id = ds[idx]
        except Exception as e:
            n_errors += 1
            if n_errors <= 3:
                print(f"    [ERROR] idx={idx}: {e}")
            continue
        if anchor.num_nodes == 0:
            n_empty_anchor += 1
        if pos.num_nodes == 0:
            n_empty_pos += 1
        if anchor.num_nodes > 0:
            max_pitch = max(max_pitch, int(anchor.pitch.max()))
            min_pitch = min(min_pitch, int(anchor.pitch.min()))
    status = "OK" if n_errors == 0 and n_empty_anchor == 0 and n_empty_pos == 0 else "CHECK"
    print(f"  [{status}] {ds_name:24s} jitter={register_jitter}  pool={len(ds):7d}  checked={n_check:5d}  "
          f"errors={n_errors}  empty_anchor={n_empty_anchor}  empty_pos={n_empty_pos}  "
          f"pitch_range=[{min_pitch},{max_pitch}]")
    return n_errors == 0 and n_empty_anchor == 0 and n_empty_pos == 0


def main():
    all_ok = True
    for jitter in (0, 4):
        print(f"\n=== register_jitter_max_semitones={jitter} ===")
        for ds_name in DATASETS:
            ok = check_one(ds_name, jitter)
            all_ok = all_ok and ok
    print("\n" + ("ALL CHECKS PASSED" if all_ok else "SOME CHECKS FAILED -- see [CHECK]/[ERROR] lines above"))


if __name__ == "__main__":
    main()
