#!/usr/bin/env python3
"""Probe: does retrieval quality depend more on pitch or on rhythm content?

Corrupts each piece two ways before encoding -- shuffling PITCH values among
notes within each part (destroys pitch content, keeps exact onset/duration
timing untouched) or shuffling DURATION values among notes within each part
(destroys the duration pattern, keeps exact pitch and onset timing
untouched). Ground-truth annotation spans (which note IDs belong to which
occurrence) are unaffected either way -- corruption only changes note
CONTENT, not which notes exist or their annotated grouping -- so retrieval
metrics stay directly comparable to the uncorrupted baseline ("none").

If pitch-shuffling barely drops scores relative to baseline while
duration-shuffling craters them, the encoder isn't using pitch content to
tell motifs apart -- it's keying on the rhythmic/durational pattern. Runs
several random seeds per corruption mode (default 5) since any single
shuffle could get lucky/unlucky.

Reuses evaluate_pattern_retrieval.py's evaluate_piece end to end -- the only
difference is PR.load_piece gets temporarily wrapped to return a corrupted
copy of the piece instead of the real one.

Usage:
    python probe_pitch_rhythm_ablation.py --checkpoint <ckpt> --cfg <cfg> \
        --pieces qualifying26 --seeds 5 --output_dir results/probe/pitch_rhythm
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import copy
import json
import random
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_pattern_retrieval as E  # noqa: E402
import pattern_retrieval as PR  # noqa: E402

MODES = ("none", "pitch", "duration")


def corrupt_piece(piece, mode, seed):
    if mode == "none":
        return piece
    piece = copy.deepcopy(piece)
    rng = random.Random(seed)
    by_part = {}
    for m in piece["measures"]:
        for n in m["notes"]:
            by_part.setdefault(n.get("part", 0), []).append(n)
    field = "pitch" if mode == "pitch" else "dur"
    for notes in by_part.values():
        values = [n[field] for n in notes]
        rng.shuffle(values)
        for n, v in zip(notes, values):
            n[field] = v
    return piece


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    seeds = 5
    if "--seeds" in argv:
        i = argv.index("--seeds")
        seeds = int(argv[i + 1])
        del argv[i:i + 2]
    args = E.parse_args(argv)
    PR.load_runtime_dependencies()
    E.patch_note_lookup()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = PR.load_model(args.checkpoint, args.cfg)
    from edge_policy import set_unconditioned_topk_edges
    if args.edge_top_k is not None:
        set_unconditioned_topk_edges(model, args.edge_top_k)

    real_load_piece = PR.load_piece
    all_runs = {}
    for mode in MODES:
        mode_seeds = [0] if mode == "none" else range(seeds)
        run_results = []
        for seed in mode_seeds:
            PR.load_piece = lambda name, _mode=mode, _seed=seed: corrupt_piece(
                real_load_piece(name), _mode, _seed)
            for name in args.pieces:
                print(f"[{mode} seed={seed}] {name}", flush=True)
                try:
                    piece_results = E.evaluate_piece(model, name, args)
                except Exception as exc:
                    piece_results = [dict(piece=name, candidate_pool=pool, status="error", error=repr(exc))
                                     for pool in args.candidate_pools]
                    print(f"    ERROR: {exc!r}", flush=True)
                run_results.extend(piece_results)
            PR.load_piece = real_load_piece
        all_runs[mode] = run_results

    summary = {}
    for mode, results in all_runs.items():
        for pool in args.candidate_pools:
            agg = E.aggregate(results, pool)
            summary.setdefault(pool, {})[mode] = dict(
                macro_exact_f1=agg["macro_exact_f1"], macro_note_coverage=agg["macro_note_coverage"],
                macro_onset_coverage=agg["macro_onset_coverage"], macro_f1=agg["macro_f1"],
                n_pieces_ok=agg["n_pieces_ok"])

    print("\n" + "=" * 78)
    print(f"{'pool':<18}{'mode':<10}{'n_ok':>6}{'exact_F1':>10}{'note_cov':>10}{'onset_cov':>10}{'hard_F1':>10}")
    for pool, by_mode in summary.items():
        for mode in MODES:
            m = by_mode.get(mode)
            if m is None:
                continue
            if m["macro_exact_f1"] is None:
                print(f"{pool:<18}{mode:<10}{m['n_pieces_ok']:>6}  ALL PIECES FAILED -- see per-piece ERROR lines above")
                continue
            print(f"{pool:<18}{mode:<10}{m['n_pieces_ok']:>6}{m['macro_exact_f1']:>10.4f}{m['macro_note_coverage']:>10.4f}"
                  f"{m['macro_onset_coverage']:>10.4f}{m['macro_f1']:>10.4f}")
        base = by_mode.get("none")
        if base and base["macro_exact_f1"]:
            for mode in ("pitch", "duration"):
                m = by_mode.get(mode)
                if m and m["macro_exact_f1"] is not None:
                    drop = 1 - m["macro_exact_f1"] / base["macro_exact_f1"]
                    print(f"  -> {mode}-shuffle drops exact_F1 by {drop:.1%} relative to baseline")

    (out / "probe_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {out / 'probe_summary.json'}")


if __name__ == "__main__":
    main()
