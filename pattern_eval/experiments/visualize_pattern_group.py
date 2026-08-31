#!/usr/bin/env python3
"""
visualize_pattern_group.py

Loads the already-saved per-window MIDI files (from analyze_transforms.py's
--save-midi) for a specific set of window indices -- typically one pattern
group found by pattern_discovery.py -- and plots their piano rolls side by
side, so you can actually see/verify what a detected "recurring pattern"
looks like musically, not just a list of window numbers.

Usage:
    python visualize_pattern_group.py \
        --analysis_dir ~/transformations/analysis_out/pretraining \
        --dataset nottingham --bars 4 \
        --windows 9 15 23 29
"""

import os
import glob
import argparse

import pretty_midi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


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
    parser.add_argument("--label", default=None, help="e.g. 'Pattern 4' for the plot title")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    analysis_dir = os.path.expanduser(args.analysis_dir)
    n = len(args.windows)
    ncols = min(4, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.5 * nrows), squeeze=False)
    axes = axes.flatten()

    for ax, w in zip(axes, args.windows):
        path = find_window_midi(analysis_dir, args.dataset, args.bars, w)
        if path is None:
            ax.set_title(f"w{w:03d} (MIDI not found)")
            ax.axis("off")
            continue
        pm = pretty_midi.PrettyMIDI(path)
        notes = [(n_.pitch, n_.start, n_.end - n_.start) for inst in pm.instruments for n_ in inst.notes]
        for pitch, start, dur in notes:
            ax.barh(pitch, dur, left=start, height=0.8, color="#4363d8", edgecolor="black", linewidth=0.3)
        ax.set_title(f"w{w:03d}", fontsize=10)
        ax.set_xlabel("sec")
        ax.set_ylabel("pitch")
        ax.grid(True, alpha=0.3)

    for ax in axes[len(args.windows):]:
        ax.set_visible(False)

    title = f"{args.dataset} {args.bars}-bar"
    if args.label:
        title += f" -- {args.label}"
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()

    out_dir = os.path.join(analysis_dir, "pattern_discovery")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.expanduser(args.out) if args.out else os.path.join(
        out_dir, f"group_{args.dataset}_{args.bars}bar_{'_'.join(f'w{w:03d}' for w in args.windows[:4])}.png"
    )
    fig.savefig(out_path, dpi=150)
    print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()
