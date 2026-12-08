#!/usr/bin/env python3
"""
build_weight_table.py

Turns measure_transform_similarity.py's raw {transform_name: mean_cosine_sim}
output into an actual {transform_name: loss_weight} table for
train_contrastive.py's --transform-weight-table.

Policy (the one actual design choice here, kept separate from measurement so
it's cheap to try a different policy without re-measuring): weight increases
WITH similarity -- transforms the pretrained backbone already treats as
close (identity, retrograde-family) get pulled HARDEST toward full
invariance (reinforcing structure the model already has reason to believe
in); transforms it already treats as far apart (rt_aug/rt_dim, elaboration)
get pulled GENTLY, instead of flat InfoNCE's current behavior of forcing
every transform to the exact same cos=1 target regardless of how
semantically different it is. Min-max rescaled into [FLOOR, FLOOR + 1.0] so
the mean weight stays close to 1.0 (keeps the loss's overall scale
comparable to the unweighted baseline, rather than silently shrinking/
inflating the effective learning rate).

Usage:
    python build_weight_table.py --in sim_rl_h10v10.json --out weights_rl_h10v10.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--floor", type=float, default=0.5,
                    help="minimum weight (least-similar transform lands here); "
                         "the most-similar transform lands at floor + 1.0.")
    args = ap.parse_args()

    sims = json.loads(args.inp.read_text())
    if not sims:
        raise SystemExit(f"{args.inp} is empty -- nothing to build a weight table from")

    lo, hi = min(sims.values()), max(sims.values())
    spread = hi - lo
    weights = {}
    for name, sim in sims.items():
        norm = (sim - lo) / spread if spread > 1e-9 else 0.5
        weights[name] = round(args.floor + norm, 4)

    print(f"=== weight table (floor={args.floor}, sim range [{lo:.4f}, {hi:.4f}]) ===")
    for name, w in sorted(weights.items(), key=lambda kv: -kv[1]):
        print(f"  {name:16s}  sim={sims[name]:.4f}  weight={w:.4f}")
    mean_w = sum(weights.values()) / len(weights)
    print(f"mean weight: {mean_w:.4f} (should be close to 1.0)")

    args.out.write_text(json.dumps(weights, indent=2))
    print(f"\n[done] wrote {args.out}")


if __name__ == "__main__":
    main()
