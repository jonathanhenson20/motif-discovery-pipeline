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

  Includes a dpitch edge feature (build_candidates now takes a pitch= kwarg
  and returns a 7th dpitch value: _clip_shift(pitch[dst]-pitch[src], 12), 26
  classes). This was cherry-picked directly into main's midi_graph.py (not
  by switching to the ismir2026 branch, which separately breaks
  Piece.from_dict/"parts") to match the new dpitch-fixed pretrain checkpoint
  (dir-bertmask-dt48-top20-dpitch-fixed, ~/runs/new_model_ckpt.zip). v1-v16
  were trained on the 6-value schema without this field -- their
  full_finetuned.ckpt files are NOT compatible with --init-ckpt warm-starts
  against a dpitch-aware backbone (different edge_fuse input size).

No masking is applied: feature extraction feeds the true tokens so the encoder
produces clean embeddings (masking is only for pretraining).
"""

from __future__ import annotations

import os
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
# Matches the 4bar-2beat-rhythm-pitch-top20 checkpoint's own config
# (exp_name graph_edge_pretrain_tismir, tag hwin4bar_vwin2beat_top20_...).
#
# The RAModel ismir2026 build_candidates replaced the old chain/temporal/k_voice
# edge scheme with an explicit horizontal (same-part) / vertical (cross-part)
# split, and now returns edge_kind instead of is_vertical + drum_pair.
#
# horizontal_window is in QUANTIZED POSITION BINS, while the training config
# specifies it in measures -- MidiGraphDataset converts with
#   horizontal_window = round(horizontal_window_measures * (pos_max + 1))
#   bar_steps         = pos_max + 1
# so with the config's horizontal_window_measures=4 and this file's POS_MAX=72:
#   bar_steps = 73, horizontal_window = 4 * 73 = 292.
# vertical_window=24 is already in bins in the config (2 beats at Q_POS=12).
#
# Both are env-overridable for backbones whose pretrain config used a different
# candidate-edge reach than the 4bar-2beat tismir default -- e.g. the
# "small-window" checkpoint (horizontal_window_measures=1, vertical_window=12).
# MUST match the backbone's own pretrain config.yaml, or the candidate edge pool
# at eval time won't match what the model was trained on. Defaults reproduce the
# tismir behavior exactly (4 / 24), so existing tismir/v24-v27 evals are
# unaffected unless the env vars are explicitly set.
BAR_STEPS = POS_MAX + 1                     # 73
HORIZONTAL_WINDOW_MEASURES = int(os.environ.get("PG_HORIZONTAL_WINDOW_MEASURES", "4"))
_VERTICAL_WINDOW = int(os.environ.get("PG_VERTICAL_WINDOW", "24"))
EDGE_KWARGS = dict(
    horizontal_window=int(round(HORIZONTAL_WINDOW_MEASURES * BAR_STEPS)),  # 292 at default
    vertical_window=_VERTICAL_WINDOW,
    bar_steps=BAR_STEPS,
    clip_dbar=4,
    clip_dpos=8,
    add_self_loops=True,
    enable_horizontal=True,
    enable_vertical=True,
    horizontal_bidirectional=True,
    vertical_bidirectional=True,
)
print(f"[pattern_graph] EDGE_KWARGS: horizontal_window_measures={HORIZONTAL_WINDOW_MEASURES} "
      f"(horizontal_window={EDGE_KWARGS['horizontal_window']} bins), "
      f"vertical_window={EDGE_KWARGS['vertical_window']} bins "
      f"(PG_HORIZONTAL_WINDOW_MEASURES/PG_VERTICAL_WINDOW env vars, defaults=4/24=tismir)")


def _quantize(x: torch.Tensor, q: int, clamp_max: int) -> torch.Tensor:
    y = torch.round(torch.clamp(x, 0.0, 6.0) * q).to(torch.long)
    return torch.clamp(y, 0, clamp_max)


def pattern_to_data(pattern: Pattern, *, part: "int | Sequence[int]" = 0,
                    bar_beats: float = 4.0) -> Data:
    """Build a ``Data`` graph from a Pattern.

    ``part`` lets callers tag the source voice. A plain int broadcasts the
    same part to every note (the original monophonic-window behavior,
    unchanged). A sequence of ints (same length as ``pattern``) tags each
    note with its own real voice -- needed for polyphonic windows (2026-10-25,
    "keep all tracks" pipeline change) where notes in one window genuinely
    come from different voices, not a single melody-extracted line.
    ``build_candidates`` already computes `same_part` as a per-edge feature
    from whatever is passed here -- this was always architecturally capable
    of multi-voice input, just never fed anything but a uniform scalar part
    before, since every window used to be melody-extracted down to one voice.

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

    if isinstance(part, (int,)):
        part_t = torch.full((n,), int(part), dtype=torch.long)
    else:
        part_seq = list(part)
        if len(part_seq) != n:
            raise ValueError(f"part sequence length {len(part_seq)} != pattern length {n}")
        part_t = torch.tensor([int(x) for x in part_seq], dtype=torch.long)
    drum = torch.zeros(n, dtype=torch.bool)
    if bar_beats and bar_beats > 0:
        bar_local = torch.floor(start / bar_beats).to(torch.long)
        within = start - bar_local.to(torch.float) * bar_beats
    else:
        bar_local = torch.zeros(n, dtype=torch.long)  # legacy: one measure
        within = start

    pos = _quantize(within, Q_POS, POS_MAX)
    dur_q = _quantize(dur, Q_DUR, DUR_MAX)

    edge_index, dbar, dpos, dpitch, same_part, edge_kind = build_candidates(
        bar_local=bar_local,
        pitch=pitch,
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
        dpitch=dpitch,
        same_part=same_part,
        edge_kind=edge_kind,   # 0 = horizontal/self-loop, 1 = vertical
    )
    data.num_nodes = n
    return data


def patterns_to_batch(patterns: Sequence[Pattern], *, bar_beats: float = 4.0):
    """Convenience: build a PyG Batch from many patterns (skips empties)."""
    from torch_geometric.data import Batch

    datas = [pattern_to_data(p, bar_beats=bar_beats) for p in patterns if p]
    return Batch.from_data_list(datas)
