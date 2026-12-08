#!/usr/bin/env python3
"""Full-piece -> PatternGraph GNN -> per-event node embeddings for the Annotated
evaluation set.

For each piece in ``Annotated/<piece>/<piece>.json`` the ENTIRE note stream (all
voices, all bars) is built into ONE graph and passed through the pretrained
PatternGraph encoder. The resulting per-node embeddings are written to
``Annotated/<piece>/<piece>_<key>.npz`` with an ``event_emb`` array whose row i
is the embedding of the note with ``midi_idx == i`` (midi_idx is contiguous
0..N-1 in these files and matches the reference ``event_emb`` row order).

This is the "feed the full melody/score into the GNN before slicing" step on the
evaluation side: nodes get whole-piece context, then ``eval.py`` pools them by
the human-annotated pattern spans in ``<piece>_ann.tsv`` and runs the LinearSVC
probe -- the reference evaluation protocol.

Graph construction mirrors ``pattern_graph.pattern_to_data`` (same quantization
and candidate-edge params, so the pretrained encoder is valid) but keeps the
TRUE per-node ``part`` and uses each note's measure number as ``bar_local``
instead of the monophonic / 4-4 shortcuts used for single-window rhythm patterns.

Usage:
  python extract_annotated_embeddings.py --key patterngraph --device cpu
  python extract_annotated_embeddings.py --piece Bach-Invention1 --device cpu
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

from ramodel.datasets.midi_graph import build_candidates
from pattern_graph import EDGE_KWARGS, Q_POS, Q_DUR, POS_MAX, DUR_MAX, _quantize
from extract_features import load_model

BASE = Path(__file__).resolve().parent.parent


def piece_to_data(measures) -> tuple[Data, np.ndarray]:
    """Build one graph for a whole piece.

    Returns the ``Data`` graph plus ``midi_idx`` (int array, one per node, in
    node order) so callers can scatter node embeddings back to event_emb rows.
    """
    pitch, within, dur, part, drum, bar_local, midi_idx = [], [], [], [], [], [], []
    for m in measures:
        bar = int(m.get("num", 1)) - 1            # true bar index (0-based)
        for n in m.get("notes", []):
            midi_idx.append(int(n["midi_idx"]))
            pitch.append(int(n["pitch"]))
            within.append(float(n["start"]))       # within-bar offset (beats)
            dur.append(float(n["dur"]))
            part.append(int(n.get("part", 0)))
            drum.append(bool(n.get("drum", False)))
            bar_local.append(bar)
    if not pitch:
        raise ValueError("piece has no notes")

    pitch_t = torch.tensor(pitch, dtype=torch.long)
    within_t = torch.tensor(within, dtype=torch.float)
    dur_t = torch.tensor(dur, dtype=torch.float)
    part_t = torch.tensor(part, dtype=torch.long)
    drum_t = torch.tensor(drum, dtype=torch.bool)
    bar_t = torch.tensor(bar_local, dtype=torch.long)

    pos = _quantize(within_t, Q_POS, POS_MAX)
    dur_q = _quantize(dur_t, Q_DUR, DUR_MAX)

    edge_index, dbar, dpos, dpitch, same_part, is_vertical, drum_pair = build_candidates(
        bar_local=bar_t, pitch=pitch_t, pos=pos, part=part_t, drum=drum_t, **EDGE_KWARGS,
    )

    data = Data(
        pitch=pitch_t, dur=dur_q, pos=pos, part=part_t, drum=drum_t,
        bar_local=bar_t, edge_index=edge_index, dbar=dbar, dpos=dpos, dpitch=dpitch,
        same_part=same_part, is_vertical=is_vertical, drum_pair=drum_pair,
    )
    data.num_nodes = pitch_t.numel()
    return data, np.asarray(midi_idx, dtype=np.int64)


@torch.no_grad()
def embed_piece(model, data, device) -> np.ndarray:
    """Per-node embeddings for one graph -> [num_nodes, dim] (node order)."""
    from torch_geometric.data import Batch
    batch = Batch.from_data_list([data]).to(device)
    h = model._shared_step(batch, infer=True)["h"]
    return h.detach().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default="patterngraph",
                    help="suffix for the output npz: <piece>_<key>.npz")
    ap.add_argument("--annotated-dir", type=Path, default=BASE / "Annotated")
    ap.add_argument("--piece", default=None,
                    help="only this piece (dir name); default = all")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    piece_dirs = sorted(p for p in args.annotated_dir.iterdir() if p.is_dir())
    if args.piece:
        piece_dirs = [p for p in piece_dirs if p.name == args.piece]
        if not piece_dirs:
            raise SystemExit(f"piece {args.piece!r} not found in {args.annotated_dir}")

    model = load_model(args.device)

    n_ok = n_skip = 0
    for pdir in piece_dirs:
        name = pdir.name
        jpath = pdir / f"{name}.json"
        if not jpath.exists():
            continue
        out = pdir / f"{name}_{args.key}.npz"
        if out.exists() and not args.overwrite:
            n_skip += 1
            continue
        try:
            piece = json.loads(jpath.read_text())
            data, midi_idx = piece_to_data(piece["measures"])
            h = embed_piece(model, data, args.device)          # [n_nodes, dim]
            n_rows = int(midi_idx.max()) + 1
            event_emb = np.zeros((n_rows, h.shape[1]), dtype=np.float32)
            event_emb[midi_idx] = h                            # row i == midi_idx i
            np.savez(out, event_emb=event_emb, midi_path=str(pdir / f"{name}.mid"))
            print(f"[ok] {name:28s} nodes={h.shape[0]} event_emb={event_emb.shape} -> {out.name}")
            n_ok += 1
        except Exception as e:
            print(f"[FAIL] {name}: {type(e).__name__}: {e}")
    print(f"\ndone: {n_ok} written, {n_skip} skipped (exists). key={args.key!r}")


if __name__ == "__main__":
    main()
