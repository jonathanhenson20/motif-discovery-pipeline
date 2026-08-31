#!/usr/bin/env python3
"""
export_pattern_group_midis.py

Copies the already-saved per-window MIDI files for a specific pattern group
(found by pattern_discovery.py) into their own clearly-named folder, so you can
just open the folder and play/drag the files into a DAW instead of hunting
through windows/ by number.

Usage:
    python export_pattern_group_midis.py \
        --analysis_dir ~/transformations/analysis_out/pretraining \
        --dataset nottingham --bars 4 \
        --group_name pattern4_exact_repeat \
        --windows 9 15 23 29 39 45 53 59 71 77 85 91 101 107 115 121
"""

import os
import glob
import shutil
import argparse


def find_window_midi(analysis_dir, dataset, bars, window):
    pattern = os.path.join(analysis_dir, dataset, f"{bars}bar_midis", "windows",
                            f"{dataset}_*_window{window:03d}.mid")
    matches = glob.glob(pattern)
    return matches[0] if matches else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis_dir", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--bars", type=int, default=4)
    parser.add_argument("--windows", type=int, nargs="+", required=True)
    parser.add_argument("--group_name", required=True, help="folder name for this group")
    args = parser.parse_args()

    analysis_dir = os.path.expanduser(args.analysis_dir)
    out_dir = os.path.join(analysis_dir, "pattern_discovery", "midi_groups",
                            f"{args.dataset}_{args.bars}bar_{args.group_name}")
    os.makedirs(out_dir, exist_ok=True)

    copied = 0
    for w in args.windows:
        src = find_window_midi(analysis_dir, args.dataset, args.bars, w)
        if src is None:
            print(f"[skip] w{w:03d} -- MIDI not found")
            continue
        dst = os.path.join(out_dir, f"w{w:03d}.mid")
        shutil.copy(src, dst)
        copied += 1

    print(f"[done] copied {copied}/{len(args.windows)} MIDI files -> {out_dir}")


if __name__ == "__main__":
    main()
