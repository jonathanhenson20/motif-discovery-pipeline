#!/usr/bin/env python3
"""
window_to_measure_map.py

Window indices (w009, w015, ...) used everywhere in centering_gap_analysis.py /
pattern_discovery.py don't say where a window actually sits in the original
score. This recomputes, for the same auto-picked song and windowing parameters
analyze_transforms.py used, each window index's real measure-number range (the
JSONL's own "num" field per measure), so you can go from "w009" to "measures
37-40" and find it in a printed score or DAW.

Usage:
    python window_to_measure_map.py --jsonl /scratch/jhenson3/datasets/processed_jsonl_files/nottingham.jsonl --chunk-bars 4
    python window_to_measure_map.py --jsonl ... --chunk-bars 4 --windows 9 15 23 29
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()

import sys
import argparse
from pathlib import Path

# (repo code folders are on sys.path via paths.add_code_paths())
import analyze_transforms as AT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl", type=Path, required=True)
    parser.add_argument("--chunk-bars", type=int, default=4)
    parser.add_argument("--stride-bars", type=int, default=None)
    parser.add_argument("--min-density", type=float, default=0.5)
    parser.add_argument("--windows", type=int, nargs="+", default=None,
                        help="only print these window indices (default: all)")
    args = parser.parse_args()
    stride_bars = args.stride_bars if args.stride_bars is not None else args.chunk_bars

    song_idx, n_win = AT.pick_best_song(args.jsonl, chunk_bars=args.chunk_bars, min_density=args.min_density)

    with open(args.jsonl) as f:
        songs = [line for line in f if line.strip()]
    import json
    song = json.loads(songs[song_idx])
    measures = song.get("measures", [])
    start_m = AT._first_full_measure(measures)

    print(f"Song {song_idx}, {len(measures)} measures, chunk_bars={args.chunk_bars}, stride_bars={stride_bars}\n")
    print(f"{'window':>8}  {'measure_num range':>20}  {'list-index range':>18}")
    print("-" * 50)

    w_idx = 0
    for s in range(start_m, len(measures) - args.chunk_bars + 1, stride_bars):
        chunk = measures[s: s + args.chunk_bars]
        if args.windows is None or w_idx in args.windows:
            first_num = chunk[0].get("num", s)
            last_num = chunk[-1].get("num", s + args.chunk_bars - 1)
            print(f"w{w_idx:03d}      measures {first_num}-{last_num}          "
                  f"list idx {s}-{s + args.chunk_bars - 1}")
        w_idx += 1


if __name__ == "__main__":
    main()
