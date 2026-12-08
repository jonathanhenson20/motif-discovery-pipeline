#!/usr/bin/env python3
"""Probe: how much pitch vs. rhythm information survives into the per-note
embeddings themselves, independent of the retrieval task and its similarity
kernel?

Fits cheap cross-validated linear probes per piece, predicting each of the
following directly from a note's embedding vector:
  - pitch height    (Ridge R^2)       -- absolute MIDI pitch
  - pitch class     (LogReg accuracy) -- pitch mod 12 (chroma), vs. chance 1/12
  - interval-prev   (Ridge R^2)       -- signed interval to the PREVIOUS note
                                          in the SAME voice/part
  - interval-next   (Ridge R^2)       -- signed interval to the NEXT note in
                                          the same voice/part
  - dpitch-all      (Ridge R^2)       -- mean dpitch (pitch[dst]-pitch[src],
                                          clipped to +/-12) over each note's
                                          INCOMING graph edges -- the same
                                          input-edge-feature-derived quantity
                                          graph_edge_pretrain_graph.py's own
                                          mean_dpitch aggregates, used here as
                                          a probe target instead of a model
                                          input, so this tests the model's
                                          OWN edge structure, not an
                                          externally-assumed "previous note
                                          in time" that may not match which
                                          notes the model actually connects
  - dpitch-horiz    (Ridge R^2)       -- same, restricted to edge_kind==0
                                          (same-part/horizontal) edges
  - dpitch-vert     (Ridge R^2)       -- same, restricted to edge_kind!=0
                                          (cross-part/vertical) edges
  - onset time      (Ridge R^2)       -- absolute onset position in the piece

interval-prev/next use a musically-defined "previous/next note in time,
same part" target -- an assumption about what SHOULD matter. dpitch-*
instead reads the graph's own edge_index/dpitch fields, so it directly tests
whether the note embedding preserves what the model was actually given as
input on its real edges, regardless of whether those line up with strict
temporal adjacency. Falls back to NaN for a piece/checkpoint pair without a
dpitch/edge_kind field (older graph_kwargs, no error, just skipped for that
target).

All are LINEAR probes -- standard, conservative choice in representation
probing, but anything encoded NONLINEARLY will be under-counted here.

Usage:
    python probe_pitch_rhythm_linear.py --checkpoint <ckpt> --cfg <cfg> --pieces qualifying26
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from sklearn.linear_model import LogisticRegression, Ridge  # noqa: E402
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score  # noqa: E402

import pattern_retrieval as PR  # noqa: E402
import compare_pattern_retrieval as HARD  # noqa: E402

TARGETS = ("pitch", "pclass", "interval_prev", "interval_next",
           "dpitch_all", "dpitch_horiz", "dpitch_vert", "onset")


def same_part_neighbor_intervals(piece, lookup):
    """midi_idx -> (interval to previous same-part note, interval to next
    same-part note), both signed semitones, ordered by onset within each
    part. Edge-of-part notes get 0.0 for the missing side."""
    by_part = {}
    for m in piece["measures"]:
        m_start = float(m["start"])
        for n in m["notes"]:
            if n["midi_idx"] in lookup:
                by_part.setdefault(n.get("part", 0), []).append(
                    (m_start + float(n["start"]), n["midi_idx"], float(n["pitch"])))
    prev_out, next_out = {}, {}
    for notes in by_part.values():
        notes.sort()
        for i, (_, idx, pitch) in enumerate(notes):
            prev_out[idx] = 0.0 if i == 0 else pitch - notes[i - 1][2]
            next_out[idx] = 0.0 if i == len(notes) - 1 else notes[i + 1][2] - pitch
    return prev_out, next_out


def build_graph_and_embed(model, concat, lookup, graph_kwargs, center):
    """Like PR.encode_ordered_notes, but also returns the raw graph Data
    object so callers can read edge_index/dpitch/edge_kind directly."""
    data = PR.build_graph(concat, **(graph_kwargs or {}))
    if data is None or not hasattr(data, "midi_idx") or data.midi_idx is None:
        raise RuntimeError("could not build a note graph with midi_idx values")
    batch = PR.Batch.from_data_list([data]).to(PR.DEVICE)
    with PR.torch.no_grad():
        h = model._shared_step(batch, infer=True)["h"].cpu().numpy()
    midi_idx = data.midi_idx.tolist()
    keep = [(lookup[m][0], m, row) for row, m in enumerate(midi_idx) if m in lookup]
    keep.sort()
    ordered_midi = [m for _, m, _ in keep]
    rows = [row for _, _, row in keep]
    emb = h[rows]
    if center:
        emb = emb - emb.mean(axis=0, keepdims=True)
    return ordered_midi, emb, data


def graph_dpitch_targets(data, ordered):
    """midi_idx -> mean incoming dpitch, split all/horizontal/vertical.
    Returns three dicts; a dict is empty if the field isn't on this graph
    (older graph_kwargs without dpitch/edge_kind)."""
    if not hasattr(data, "dpitch") or data.dpitch is None:
        return {}, {}, {}
    dpitch = data.dpitch.float()
    dst = data.edge_index[1]
    midi_idx = data.midi_idx.tolist()
    n = len(midi_idx)

    def aggregate(mask=None):
        d = dpitch[mask] if mask is not None else dpitch
        e_dst = dst[mask] if mask is not None else dst
        sums = PR.torch.zeros(n)
        counts = PR.torch.zeros(n)
        sums.index_add_(0, e_dst, d)
        counts.index_add_(0, e_dst, PR.torch.ones_like(d))
        mean = (sums / counts.clamp_min(1.0)).numpy()
        return {m: mean[i] for i, m in enumerate(midi_idx)}

    all_d = aggregate()
    if hasattr(data, "edge_kind") and data.edge_kind is not None:
        horiz_d = aggregate(data.edge_kind == 0)
        vert_d = aggregate(data.edge_kind != 0)
    else:
        horiz_d, vert_d = {}, {}
    return all_d, horiz_d, vert_d


def r2(emb, y, folds):
    y = (y - y.mean()) / (y.std() + 1e-8)
    kf = KFold(n_splits=folds, shuffle=True, random_state=0)
    return cross_val_score(Ridge(alpha=1.0), emb, y, cv=kf, scoring="r2").mean()


def pool_windows(emb, values_by_key, window_size):
    """Non-overlapping windows of `window_size` consecutive (already
    time-ordered) notes -> mean-pooled embedding + mean-pooled target per
    window, for each key in values_by_key. This is the SAME operation
    retrieval actually does (mean-pool a span's note embeddings into one
    vector) -- comparing R^2 here against the per-note R^2 tests whether
    pooling itself is where a signal gets diluted, independent of whether
    it exists per-note."""
    n = emb.shape[0]
    n_windows = n // window_size
    if n_windows < 1:
        return None, {}
    pooled_emb = np.stack([
        emb[i * window_size:(i + 1) * window_size].mean(axis=0) for i in range(n_windows)])
    pooled_targets = {}
    for key, vals in values_by_key.items():
        pooled_targets[key] = np.array([
            vals[i * window_size:(i + 1) * window_size].mean() for i in range(n_windows)])
    return pooled_emb, pooled_targets


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default=PR.DEFAULT_CHECKPOINT)
    ap.add_argument("--cfg", default=PR.DEFAULT_CFG)
    ap.add_argument("--pieces", type=HARD._parse_pieces, default="qualifying26")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--no-center-embeddings", action="store_true")
    ap.add_argument("--window-size", type=int, default=1,
                    help="If > 1, ALSO mean-pool notes into non-overlapping windows of this "
                         "size (matching retrieval's own span pooling) and report pitch/dpitch/"
                         "onset R^2 on the pooled vectors alongside the per-note numbers, to test "
                         "whether pooling itself dilutes a signal that exists at the note level.")
    args = ap.parse_args()

    PR.load_runtime_dependencies()
    model = PR.load_model(args.checkpoint, args.cfg)

    rows = []
    windowed_rows = []
    header = "".join(f"{t:>13}" for t in TARGETS)
    print(f"{'piece':<32}{header}")
    for name in args.pieces:
        try:
            piece = PR.load_piece(name)
            lookup = PR._note_lookup(piece)
            concat, *_ = PR.concatenate_parts(piece)
            graph_kwargs = PR.graph_kwargs_from_cfg(args.cfg)
            ordered, emb, data = build_graph_and_embed(
                model, concat, lookup, graph_kwargs, center=not args.no_center_embeddings)
        except Exception as exc:
            print(f"  skip {name}: {exc!r}")
            continue
        n = len(ordered)
        if n < args.folds * 2:
            print(f"  skip {name}: only {n} notes, need >= {args.folds * 2}")
            continue

        pitches = np.array([lookup[m][1] for m in ordered], dtype=float)
        onsets = np.array([lookup[m][0] for m in ordered], dtype=float)
        pclass = np.array([int(p) % 12 for p in pitches])
        prev_by_idx, next_by_idx = same_part_neighbor_intervals(piece, lookup)
        prev_iv = np.array([prev_by_idx.get(m, 0.0) for m in ordered], dtype=float)
        next_iv = np.array([next_by_idx.get(m, 0.0) for m in ordered], dtype=float)
        all_d, horiz_d, vert_d = graph_dpitch_targets(data, ordered)

        result = {"pitch": r2(emb, pitches, args.folds), "onset": r2(emb, onsets, args.folds),
                  "interval_prev": r2(emb, prev_iv, args.folds), "interval_next": r2(emb, next_iv, args.folds)}
        for key, d in (("dpitch_all", all_d), ("dpitch_horiz", horiz_d), ("dpitch_vert", vert_d)):
            if d:
                vals = np.array([d.get(m, 0.0) for m in ordered], dtype=float)
                result[key] = r2(emb, vals, args.folds) if vals.std() > 1e-8 else float("nan")
            else:
                result[key] = float("nan")

        counts = np.bincount(pclass, minlength=12)
        if counts[counts > 0].min() >= args.folds:
            skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=0)
            result["pclass"] = cross_val_score(LogisticRegression(max_iter=2000), emb, pclass,
                                               cv=skf, scoring="accuracy").mean()
        else:
            result["pclass"] = float("nan")

        rows.append((name, result))
        line = "".join(
            (f"{result[t]:>+13.3f}" if result[t] == result[t] else f"{'--':>13}") for t in TARGETS)
        print(f"{name:<32}{line}")

        if args.window_size > 1:
            values_by_key = {"pitch": pitches, "onset": onsets}
            if all_d:
                values_by_key["dpitch_all"] = np.array([all_d.get(m, 0.0) for m in ordered])
            pooled_emb, pooled_targets = pool_windows(emb, values_by_key, args.window_size)
            if pooled_emb is not None and pooled_emb.shape[0] >= args.folds * 2:
                w_result = {k: r2(pooled_emb, v, args.folds) for k, v in pooled_targets.items()}
                windowed_rows.append((name, w_result))

    print()
    if rows:
        for t in TARGETS:
            vals = [r[1][t] for r in rows]
            mean = np.nanmean(vals)
            n_ok = sum(1 for v in vals if v == v)
            print(f"mean {t:<14} across {n_ok:>2}/{len(rows)} pieces: {mean:+.4f}")
    else:
        print("no pieces produced enough notes to probe")

    if args.window_size > 1:
        print(f"\n--- pooled into {args.window_size}-note windows (matching retrieval's own "
              f"span pooling) ---")
        if windowed_rows:
            keys = sorted({k for _, r in windowed_rows for k in r})
            for k in keys:
                vals = [r.get(k, float("nan")) for _, r in windowed_rows]
                note_mean = np.nanmean([r[1].get(k, float("nan")) for r in rows])
                win_mean = np.nanmean(vals)
                n_ok = sum(1 for v in vals if v == v)
                print(f"mean {k:<14} across {n_ok:>2}/{len(windowed_rows)} pieces: "
                      f"{win_mean:+.4f}   (per-note was {note_mean:+.4f})")
        else:
            print("no pieces produced enough windows to probe")


if __name__ == "__main__":
    main()
