#!/usr/bin/env python3
"""Sample reference patterns from a compiled dataset and render each one plus
all four rhythm transforms to MIDI, so they can be listened to.

For each sampled pattern a folder is written containing:
    ref.mid  rt_aug.mid  rt_dim.mid  ra.mid  ra_off.mid  ra_an.mid
A manifest.json records the source piece/measure and the params used.

Usage:
    python render_transforms.py --dataset cocopops --num 25 --seed 0
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import rhythm_transform as R

BASE = Path(__file__).resolve().parent.parent
DATASETS = ("cocopops", "essen", "nottingham")

# Transforms to render: name -> (callable, kwargs). Random transforms get a
# per-pattern seed injected at call time.
RT_AUG_ALPHA = 2.0
RT_DIM_ALPHA = 0.5


def iter_pattern_candidates(jsonl_path, min_notes=3):
    """Yield (song_index, piece_name, measure_index, measure_num, notes) for
    every measure with at least ``min_notes`` notes."""
    with jsonl_path.open() as f:
        for song_index, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            song = json.loads(line)
            piece = song.get("metadata", {}).get("piece_name", f"song{song_index}")
            for m_idx, measure in enumerate(song.get("measures", [])):
                notes = measure.get("notes", [])
                if len(notes) >= min_notes:
                    yield song_index, piece, m_idx, measure.get("num"), notes


def render_pattern(ref, out_dir, seed):
    """Render ref + all four transforms into ``out_dir``. Returns params used."""
    out_dir.mkdir(parents=True, exist_ok=True)
    renders = {
        "ref": ref,
        "rt_aug": R.rt(ref, alpha=RT_AUG_ALPHA),
        "rt_dim": R.rt(ref, alpha=RT_DIM_ALPHA),
        "ra": R.ra(ref, seed=seed),
        "ra_off": R.ra_off(ref, seed=seed),
        "ra_an": R.ra_an(ref, seed=seed),
    }
    for name, pat in renders.items():
        R.pattern_to_midi(pat, out_dir / f"{name}.mid")
    return {
        "rt_aug_alpha": RT_AUG_ALPHA,
        "rt_dim_alpha": RT_DIM_ALPHA,
        "ra_seed": seed,
        "ra_off_seed": seed,
        "ra_an_seed": seed,
        "n_notes": len(ref),
        "n_notes_ra_an": len(renders["ra_an"]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--num", type=int, default=25, help="patterns to sample")
    parser.add_argument("--min-notes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jsonl-dir", type=Path, default=BASE / "compiled_jsonl")
    parser.add_argument("--out-dir", type=Path, default=BASE / "transform_renders")
    args = parser.parse_args()

    jsonl_path = args.jsonl_dir / f"{args.dataset}_processed.jsonl"
    if not jsonl_path.exists():
        raise FileNotFoundError(jsonl_path)

    candidates = list(iter_pattern_candidates(jsonl_path, args.min_notes))
    if not candidates:
        print(f"[{args.dataset}] no measures with >= {args.min_notes} notes")
        return

    rng = random.Random(args.seed)
    n = min(args.num, len(candidates))
    chosen = rng.sample(candidates, n)

    out_root = args.out_dir / args.dataset
    out_root.mkdir(parents=True, exist_ok=True)

    manifest = []
    for i, (song_index, piece, m_idx, m_num, notes) in enumerate(chosen):
        ref = R.notes_to_pattern(notes)
        pat_dir = out_root / f"pattern_{i:04d}"
        params = render_pattern(ref, pat_dir, seed=args.seed + i)
        manifest.append(
            {
                "pattern_id": f"pattern_{i:04d}",
                "dataset": args.dataset,
                "piece_name": piece,
                "song_index": song_index,
                "measure_index": m_idx,
                "measure_num": m_num,
                "params": params,
            }
        )

    with (out_root / "manifest.json").open("w") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"[{args.dataset}] rendered {len(manifest)} patterns "
        f"x 6 MIDI -> {out_root}"
    )


if __name__ == "__main__":
    main()
