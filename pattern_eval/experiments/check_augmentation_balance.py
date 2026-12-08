#!/usr/bin/env python3
"""Empirically measure how often the CL training pipeline's augmentation pool
picks a pitch-altering vs. rhythm-altering transform, using the SAME
running-deficit selection logic (_random_transform in dataset.py) training
actually uses -- not just eyeballing the pool's static composition.

Run from wherever dataset.py/pitch_transforms.py/rhythm_transform.py live
(e.g. local_m2bert_bundle/code or local_train_bundle/code):
    python check_augmentation_balance.py --draws 5000
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import argparse
import random
import sys
from collections import Counter

sys.path.insert(0, ".")
import dataset as D  # noqa: E402

# Categorize each named transform by what it actually changes. "r" (full
# retrograde) reverses both pitch order and rhythm, so it counts toward both.
PITCH_TRANSFORMS = {"sp_pt", "ci", "contour_scale", "imeta_contour"}
RHYTHM_TRANSFORMS = {"rt_aug", "rt_dim", "elaboration", "contraction", "imeta_rhythm"}
BOTH_TRANSFORMS = {"r"}
NEITHER_TRANSFORMS = {"identity"}

# A synthetic 8-note window with a clear key/meter context, long enough for
# elaboration/contraction to have eligible gaps/weak notes most of the time.
SAMPLE_PAT = [(60 + (i % 5), i * 1.0, 1.0) for i in range(8)]
KEY_SIG = 0
BAR_BEATS = 4.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=5000)
    args = ap.parse_args()

    counts = Counter()  # the SAME running-deficit counter _random_transform uses
    picked = Counter()
    for i in range(args.draws):
        seed = random.Random(("balance-check", i)).randrange(2**31)
        _, name = D._random_transform(SAMPLE_PAT, KEY_SIG, seed, counts=counts,
                                       return_name=True, bar_beats=BAR_BEATS)
        picked[name] += 1

    total = sum(picked.values())
    pitch = sum(picked[n] for n in PITCH_TRANSFORMS)
    rhythm = sum(picked[n] for n in RHYTHM_TRANSFORMS)
    both = sum(picked[n] for n in BOTH_TRANSFORMS)
    neither = sum(picked[n] for n in NEITHER_TRANSFORMS)

    print(f"{args.draws} draws, {total} succeeded\n")
    print(f"{'transform':<16}{'category':<10}{'count':>8}{'share':>9}")
    for name, cnt in picked.most_common():
        cat = ("pitch" if name in PITCH_TRANSFORMS else
               "rhythm" if name in RHYTHM_TRANSFORMS else
               "both" if name in BOTH_TRANSFORMS else "neither")
        print(f"{name:<16}{cat:<10}{cnt:>8}{cnt/total:>9.1%}")

    print(f"\npitch-only:   {pitch:>6}  ({pitch/total:.1%})")
    print(f"rhythm-only:  {rhythm:>6}  ({rhythm/total:.1%})")
    print(f"both (r):     {both:>6}  ({both/total:.1%})")
    print(f"neither (id): {neither:>6}  ({neither/total:.1%})")
    print(f"\nrhythm-affecting (rhythm-only + both): {(rhythm+both)/total:.1%}")
    print(f"pitch-affecting  (pitch-only + both):  {(pitch+both)/total:.1%}")
    print("\n(separately, m2bert_dataset.py's jitter layer applies an "
          "independent pitch jitter w.p. 0.5 and rhythm jitter w.p. 0.5 on "
          "top of whichever transform above was picked -- that part IS "
          "genuinely 50/50, this script only measures the main pool draw.)")


if __name__ == "__main__":
    main()
