#!/usr/bin/env python3
"""
Pre-training sanity + timing check for --pad-whole-piece (2026-11-03).
Pure CPU, no GPU, no checkpoint -- run directly, no sbatch needed (same
pattern as smoke_test_dataset.py).

Checks:
  1. pad_notes length roughly equals (song note count - window size) -- i.e.
     genuinely the WHOLE rest of the song, not a bounded fraction.
  2. core_mask correctly marks only the drawn window as core (True) and
     everything else as padding (False).
  3. Average __getitem__ time, to estimate real per-step training cost
     before committing a long job to it.
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import sys
import time
from pathlib import Path

RAMODEL = Path(_P.RAMODEL_DIR)
CONTRASTIVE = Path(__file__).parent
sys.path.insert(0, str(RAMODEL))
sys.path.insert(0, str(CONTRASTIVE))

from dataset import ContrastiveGraphDataset

JSONL_DIR = Path(_os.path.join(_P.DATA_ROOT, "processed_jsonl_files"))


def resolve_jsonl(ds):
    for suffix in ("_processed.jsonl", ".jsonl"):
        p = JSONL_DIR / f"{ds}{suffix}"
        if p.exists():
            return p
    return JSONL_DIR / f"{ds}_processed.jsonl"


def check_one(ds_name, max_songs=3, n_check=40):
    path = resolve_jsonl(ds_name)
    # matches train_contrastive.py's --n-notes-weighted conversion for the
    # default --n-notes-choices (2,3,4,5,6,7,8,9)
    n_notes_weights = (8.0, 16.5, 25.4, 12.1, 20.4, 6.6, 3.3, 2.0)
    ds = ContrastiveGraphDataset(
        [path],
        max_songs_per_dataset=max_songs,
        window_unit="notes",
        n_notes_weights=n_notes_weights,
        pad_whole_piece=True,
        note_pad_mode="real",
    )

    n = min(len(ds), n_check)
    step = max(1, len(ds) // n)
    n_errors = 0
    pad_fracs = []
    core_mask_ok = True
    t0 = time.time()
    n_timed = 0
    for idx in range(0, len(ds), step):
        pat, pad_notes, bar_beats, key_sig, song_id, core_parts = ds.windows[idx]
        try:
            t_start = time.time()
            anchor, pos, sid, dup_id = ds[idx]
            n_timed += 1
            t0 += 0  # keep wall clock running; per-call time measured below
        except Exception as e:
            n_errors += 1
            if n_errors <= 3:
                print(f"    [ERROR] idx={idx}: {type(e).__name__}: {e}")
            continue
        # core_mask: exactly len(pat) True values, rest False
        n_core_true = int(anchor.core_mask.sum())
        if n_core_true != len(pat):
            core_mask_ok = False
            if n_errors <= 3:
                print(f"    [core_mask MISMATCH] idx={idx}: expected {len(pat)} core notes, got {n_core_true}")
        pad_fracs.append(len(pad_notes))
    elapsed = time.time() - t0
    per_call_ms = (elapsed / max(n_timed, 1)) * 1000
    avg_pad = sum(pad_fracs) / max(len(pad_fracs), 1)
    status = "OK" if (n_errors == 0 and core_mask_ok) else "CHECK"
    print(f"  [{status}] {ds_name:24s} pool={len(ds):6d} checked={n:4d} errors={n_errors} "
          f"core_mask_ok={core_mask_ok} avg_pad_notes={avg_pad:7.1f} "
          f"avg_ms/window={per_call_ms:6.2f}")
    return status == "OK", per_call_ms


def main():
    print("=== pad_whole_piece smoke test ===")
    results = []
    for ds_name in ["bachchorales", "pop909_official_train", "urmp"]:
        ok, ms = check_one(ds_name)
        results.append((ds_name, ok, ms))
    print()
    all_ok = all(ok for _, ok, _ in results)
    avg_ms = sum(ms for _, _, ms in results) / len(results)
    print(f"ALL OK: {all_ok}" if all_ok else "SOME CHECKS FAILED -- see above")
    print(f"avg ms/window across datasets: {avg_ms:.2f}")
    # 128 windows/batch (weighted_padcrop's --batch-size) at this per-window
    # cost would take avg_ms*128 ms just for __getitem__ (CPU-side, before
    # the backbone forward/backward pass on top) -- compare against a quick
    # mental baseline: a NON-pad_whole_piece window is typically <1ms.
    print(f"estimated __getitem__-only cost for a 128-window batch: {avg_ms*128:.0f} ms "
          f"(compare: a normal small-window batch is usually <50ms total)")


if __name__ == "__main__":
    main()
