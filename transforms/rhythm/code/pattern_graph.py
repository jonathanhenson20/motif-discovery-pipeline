#!/usr/bin/env python3
"""Convert a rhythm-transform Pattern into the torch_geometric ``Data`` graph
that the PatternGraph checkpoint expects.

This fulfills the ``to_data`` seam noted in rhythm_transform.py. The node/edge
encoding mirrors ramodel.datasets.MidiGraphDataset exactly (so the pretrained
GraphFrontend embeddings are valid):

  node fields (used by the frontend):
    pos   = round(clamp(start, 0, 6) * 12)  -> 0..72   (within-bar position)
    dur   = round(clamp(dur,   0, 6) * 12)  -> 0..72
    pitch = 0..255   (drums would be +128; rhythm patterns are pitched 0..127)
  plus part, drum, bar_local used to build candidate edges.

  edge structure + relative features come straight from build_candidates with
  the checkpoint's params (max_dt=48, clip_dbar=4, clip_dpos=8, directed).

No masking is applied: feature extraction feeds the true tokens so the encoder
produces clean embeddings (masking is only for pretraining).
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import torch
from torch_geometric.data import Data

from ramodel.datasets.midi_graph import build_candidates

Note = Tuple[int, float, float]  # (pitch, onset, dur)
Pattern = List[Note]

# Quantization / clamping, matching MidiGraphDataset defaults.
Q_POS = 12
Q_DUR = 12
POS_MAX = 6 * 12  # 72
DUR_MAX = 6 * 12  # 72

# Candidate-edge params, matching the checkpoint config (config.yaml / params).
EDGE_KWARGS = dict(
    k_voice=6,
    k_voice_drum=3,
    max_dt=48,
    clip_dbar=4,
    clip_dpos=8,
    add_self_loops=True,
    enable_chain=True,
    enable_vertical=True,
    enable_temporal=True,
    undirected=False,
)


def _quantize(x: torch.Tensor, q: int, clamp_max: int) -> torch.Tensor:
    y = torch.round(torch.clamp(x, 0.0, 6.0) * q).to(torch.long)
    return torch.clamp(y, 0, clamp_max)


def pattern_to_data(pattern: Pattern, *, part: int = 0,
                    bar_beats: float = 4.0) -> Data:
    """Build a ``Data`` graph from a Pattern.

    ``part`` lets callers tag the source voice; rhythm patterns are a single
    monophonic, non-drum part.

    ``bar_beats`` is the bar length in beats (e.g. 4.0 for 4/4). Note onsets are
    split into a bar index (``bar_local = floor(start / bar_beats)``) and a
    within-bar position (``pos = quantize(start mod bar_beats)``). This is what
    the pretrained encoder expects for multi-bar windows: it uses ``bar_local``
    to build the temporal/vertical edge graph and the ``dbar`` edge feature.
    With ``bar_beats <= 0`` every note collapses to bar 0 (legacy single-bar
    behavior), in which case onsets past beat 6 are clamped together by
    ``_quantize`` — the multi-bar squashing this argument was added to fix.
    """
    if not pattern:
        raise ValueError("cannot build a graph from an empty pattern")

    pitch = torch.tensor([int(p) for p, _, _ in pattern], dtype=torch.long)
    start = torch.tensor([float(r) for _, r, _ in pattern], dtype=torch.float)
    dur = torch.tensor([float(d) for _, _, d in pattern], dtype=torch.float)
    n = pitch.numel()

    part_t = torch.full((n,), int(part), dtype=torch.long)
    drum = torch.zeros(n, dtype=torch.bool)
    if bar_beats and bar_beats > 0:
        bar_local = torch.floor(start / bar_beats).to(torch.long)
        within = start - bar_local.to(torch.float) * bar_beats
    else:
        bar_local = torch.zeros(n, dtype=torch.long)  # legacy: one measure
        within = start

    pos = _quantize(within, Q_POS, POS_MAX)
    dur_q = _quantize(dur, Q_DUR, DUR_MAX)

    edge_index, dbar, dpos, same_part, is_vertical, drum_pair = build_candidates(
        bar_local=bar_local,
        pos=pos,
        part=part_t,
        drum=drum,
        **EDGE_KWARGS,
    )

    data = Data(
        pitch=pitch,
        dur=dur_q,
        pos=pos,
        part=part_t,
        drum=drum,
        bar_local=bar_local,
        edge_index=edge_index,
        dbar=dbar,
        dpos=dpos,
        same_part=same_part,
        is_vertical=is_vertical,
        drum_pair=drum_pair,
    )
    data.num_nodes = n
    return data


def patterns_to_batch(patterns: Sequence[Pattern], *, bar_beats: float = 4.0):
    """Convenience: build a PyG Batch from many patterns (skips empties)."""
    from torch_geometric.data import Batch

    datas = [pattern_to_data(p, bar_beats=bar_beats) for p in patterns if p]
    return Batch.from_data_list(datas)
