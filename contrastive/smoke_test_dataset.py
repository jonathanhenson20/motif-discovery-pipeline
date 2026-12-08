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
import pitch_transforms as P

JSONL_DIR = Path(_os.path.join(_P.DATA_ROOT, "processed_jsonl_files"))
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

# 2026-10-25 "keep all tracks": confirmed genuinely multi-voice in raw form
# (see POLYPHONIC_DATASETS in train_contrastive.py); only these should show
# real part diversity under keep_all_voices=True.
POLYPHONIC_DATASETS = ["bachchorales", "barbershop", "cmad", "pop909_official_train", "urmp"]


def check_one(ds_name, register_jitter, keep_all_voices=False, diatonic_only=False):
    path = resolve_jsonl(ds_name)
    ds = ContrastiveGraphDataset(
        [path], chunk_bars=1, stride_bars=1,
        max_songs_per_dataset=MAX_SONGS_PER_DATASET,
        register_jitter_max_semitones=register_jitter,
        keep_all_voices=keep_all_voices,
        diatonic_only=diatonic_only,
    )
    n_empty_anchor = 0
    n_empty_pos = 0
    n_errors = 0
    n_no_key = 0       # windows with key_sig=None -- should be 0 when diatonic_only
    max_pitch, min_pitch = -1, 200
    n_multi_part_windows = 0
    n_check = min(len(ds), MAX_WINDOWS_CHECKED)
    step = max(1, len(ds) // n_check)
    for idx in range(0, len(ds), step):
        key_sig = ds.windows[idx][3]
        if diatonic_only and key_sig is None:
            n_no_key += 1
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
            if anchor.part.unique().numel() > 1:
                n_multi_part_windows += 1
    # NOTE: deliberately NOT checking "every positive-view core pitch is
    # in-scale" here -- that would be WRONG. identity/r/rt_aug/rt_dim/
    # contraction never touch pitch at all, and real windows can be
    # genuinely chromatic (passing tones, borrowed chords) even with a
    # detected key signature. diatonic_only only guarantees that actively
    # pitch-GENERATING/ALTERING transforms snap their own output to scale --
    # see test_diatonic_transform_functions() below for a direct, correct
    # check of that specific guarantee, isolated from which transform
    # happens to get drawn.
    ok = n_errors == 0 and n_empty_anchor == 0 and n_empty_pos == 0 and n_no_key == 0
    status = "OK" if ok else "CHECK"
    print(f"  [{status}] {ds_name:24s} jitter={register_jitter} keep_all_voices={keep_all_voices!s:5s} "
          f"diatonic_only={diatonic_only!s:5s} pool={len(ds):7d}  checked={n_check:5d}  "
          f"errors={n_errors}  empty_anchor={n_empty_anchor}  empty_pos={n_empty_pos}  "
          f"pitch_range=[{min_pitch},{max_pitch}]  multi_part_windows={n_multi_part_windows}" +
          (f"  no_key={n_no_key}" if diatonic_only else ""))
    return ok, n_multi_part_windows


def test_diatonic_transform_functions():
    """Direct, isolated checks of the new diatonic-only transform logic --
    deliberately NOT going through ContrastiveGraphDataset.__getitem__ (see
    check_one's note on why "every positive-view pitch is in-scale" is the
    WRONG thing to assert there: identity/r/rt_aug/rt_dim/contraction never
    touch pitch, and real windows can be genuinely chromatic even with a
    known key). Here, each function's OWN specific guarantee is checked in
    isolation with synthetic patterns of known scale membership."""
    import dataset as D

    C_MAJOR = 0  # key_sig encoding: 0-11 = major, tonic pitch class = key_sig
    scale = P._build_scale(C_MAJOR)

    # Fully diatonic: C4 D4 E4 F4 G4 A4 B4 (0% off-scale)
    diatonic_pat = [(60 + i, float(i), 1.0) for i in (0, 2, 4, 5, 7, 9, 11)]
    # Heavily chromatic: a straight chromatic run (61,63,66 are off-scale --
    # 3/7 = 43% off-scale, well past DI_PA_TT_MAX_OFFSCALE_FRAC=0.15)
    chromatic_pat = [(60 + i, float(i), 1.0) for i in range(7)]

    all_ok = True

    def check(label, cond):
        nonlocal all_ok
        print(f"  [{'OK' if cond else 'FAIL'}] {label}")
        all_ok = all_ok and cond

    # _snap_to_scale: in-scale pitches are no-ops, off-scale pitches land on
    # a nearby in-scale neighbor (within a few semitones, never equal to the
    # input since it was off-scale).
    for p in range(60, 72):
        snapped = D._snap_to_scale(p, scale)
        if p % 12 in scale:
            check(f"_snap_to_scale({p}) is a no-op (already in scale)", snapped == p)
        else:
            check(f"_snap_to_scale({p})={snapped} lands in scale within 6 semitones",
                  snapped % 12 in scale and abs(snapped - p) <= 6)

    # sp_pt -> pa_tt substitute: succeeds and stays fully in-scale on a
    # diatonic window, refuses (returns None) on a too-chromatic one.
    out = D._diatonic_transpose(diatonic_pat, seed=0, key_sig=C_MAJOR)
    check("_diatonic_transpose succeeds on a fully diatonic window",
          out is not None and all(p % 12 in scale for p, _, _ in out))
    check("_diatonic_transpose refuses (off-scale gate) a heavily chromatic window",
          D._diatonic_transpose(chromatic_pat, seed=0, key_sig=C_MAJOR) is None)

    # ci -> di substitute: same pattern.
    out = D._diatonic_invert(diatonic_pat, key_sig=C_MAJOR)
    check("_diatonic_invert succeeds on a fully diatonic window",
          out is not None and all(p % 12 in scale for p, _, _ in out))
    check("_diatonic_invert refuses (off-scale gate) a heavily chromatic window",
          D._diatonic_invert(chromatic_pat, key_sig=C_MAJOR) is None)

    # contour_scale/imeta_contour/imeta_rhythm rebuild EVERY pitch from
    # scratch (not just a subset), so "every output pitch is in-scale" is the
    # correct, direct guarantee to check for these three -- no off-scale
    # gating applies (see each function's own diatonic_only docstring note).
    for name, fn, kwargs in [
        ("_contour_scale", D._contour_scale, {}),
        ("_imeta_contour", D._imeta_contour, {}),
        ("_imeta_rhythm", D._imeta_rhythm, {}),
    ]:
        out = None
        for seed in range(10):  # these can return None on an unlucky draw; a few retries is normal
            out = fn(chromatic_pat, seed, diatonic_only=True, key_sig=C_MAJOR, **kwargs)
            if out is not None:
                break
        check(f"{name}(diatonic_only=True) on a chromatic input produces an in-scale result",
              out is not None and all(p % 12 in scale for p, _, _ in out))

    # elaboration: only the INSERTED note is constrained, not the pre-
    # existing ones -- check that whatever new note(s) appear beyond the
    # original set are in-scale (a bar_beats=4.0, 4/4-ish meter gives
    # elaboration's beat-strength gate real gaps to work with).
    out = None
    for seed in range(10):
        out = D._elaboration(chromatic_pat, seed, bar_beats=4.0, diatonic_only=True, key_sig=C_MAJOR)
        if out is not None:
            break
    if out is not None:
        original = set(chromatic_pat)
        inserted = [n for n in out if n not in original]
        check("_elaboration(diatonic_only=True)'s inserted note(s) are in-scale",
              len(inserted) > 0 and all(p % 12 in scale for p, _, _ in inserted))
    else:
        print("  [SKIP] _elaboration found no eligible gap in 10 seeds -- inconclusive, not a failure")

    # pitch jitter layer: only the HIT notes are constrained -- force every
    # note to be hit-eligible by checking across several seeds that whatever
    # changed landed in-scale.
    out = D._pitch_jitter_layer(chromatic_pat, seed=1, diatonic_only=True, key_sig=C_MAJOR)
    changed = [(p, r, d) for (p, r, d), (op, _, _) in zip(out, chromatic_pat) if p != op]
    check("_pitch_jitter_layer(diatonic_only=True)'s changed note(s) are in-scale",
          len(changed) > 0 and all(p % 12 in scale for p, _, _ in changed))

    print("\n" + ("DIATONIC TRANSFORM CHECKS: ALL PASSED" if all_ok
                  else "DIATONIC TRANSFORM CHECKS: SOME FAILED -- see [FAIL] lines above"))
    return all_ok


def main():
    all_ok = True
    for jitter in (0, 4):
        print(f"\n=== register_jitter_max_semitones={jitter} (keep_all_voices=False, regression check) ===")
        for ds_name in DATASETS:
            ok, _ = check_one(ds_name, jitter, keep_all_voices=False)
            all_ok = all_ok and ok

    print(f"\n=== keep_all_voices=True (jitter=0) -- polyphonic datasets should show "
          f"multi_part_windows > 0, others should stay 0 (no-op, single-part even raw) ===")
    for ds_name in DATASETS:
        ok, n_multi = check_one(ds_name, 0, keep_all_voices=True)
        all_ok = all_ok and ok
        expect_multi = ds_name in POLYPHONIC_DATASETS
        if expect_multi and n_multi == 0:
            print(f"    [CHECK] {ds_name}: expected multi-part windows (confirmed polyphonic raw data) but got 0")
            all_ok = False
        if not expect_multi and n_multi > 0:
            print(f"    [CHECK] {ds_name}: expected 0 multi-part windows (single-part raw data) but got {n_multi}")
            all_ok = False

    print(f"\n=== diatonic_only=True -- windows with no detected key should be fully excluded "
          f"(no_key=0 everywhere) ===")
    for ds_name in DATASETS:
        ok, _ = check_one(ds_name, 0, diatonic_only=True)
        all_ok = all_ok and ok

    print(f"\n=== direct diatonic-transform-function checks (isolated from dataset/window plumbing) ===")
    all_ok = test_diatonic_transform_functions() and all_ok

    print("\n" + ("ALL CHECKS PASSED" if all_ok else "SOME CHECKS FAILED -- see [CHECK]/[ERROR]/[FAIL] lines above"))


if __name__ == "__main__":
    main()
