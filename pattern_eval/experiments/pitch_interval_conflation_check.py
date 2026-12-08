"""
Tests whether the model conflates motif 1 (Bach-Invention1) with OTHER,
unrelated stepwise material elsewhere in the piece -- i.e. whether it's
keying on generic interval size/shape (dpitch) rather than genuine motif
identity. Compares mean cosine similarity of:
  (a) motif-1 notes <-> OTHER stepwise notes (not motif 1, |interval to
      previous same-voice note| <= 2 semitones)
  (b) motif-1 notes <-> OTHER leap-heavy notes (not motif 1, |interval| >= 5)
If (a) >> (b), that supports the conflation hypothesis -- the model treats
generic small-interval motion as motif-1-like regardless of true identity.
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import sys
# (repo code folders are on sys.path via paths.add_code_paths())
import numpy as np
import torch
from torch_geometric.data import Batch
from ramodel.datasets.midi_graph import MidiGraphDataset
from ramodel.datasets.midi import MidiDataset, Piece

from urpattern_eval import load_model, load_piece, load_annotations, DEVICE

CKPT = _P.run_path("40songs_1bar_v19/backbone_finetuned.ckpt")
CFG = _os.path.join(_P.PRETRAIN_HOME, "graph_edge_pretrain_dpitch_fixed/config.yaml")
STEP_THRESHOLD = 2   # semitones, <= this counts as "step"
LEAP_THRESHOLD = 5   # semitones, >= this counts as "leap"

model = load_model(CKPT, CFG)
piece_dict = load_piece("Bach-Invention1")
note_to_motif = load_annotations("Bach-Invention1")

piece = Piece.from_dict(piece_dict)

class _Single:
    pieces = None
    def __len__(self): return 1
    def __getitem__(self, _):
        return MidiDataset.collect_notes(MidiDataset, self.pieces[0].measures, self.pieces[0].name)

ds = _Single()
ds.pieces = [piece]
graph_ds = MidiGraphDataset(base_dataset=ds, p_mask_pitch=0.0, p_mask_dur=0.0, p_mask_pos=0.0)
data = graph_ds[0]
midi_idx_list = data.midi_idx.tolist()
batch = Batch.from_data_list([data]).to(DEVICE)
with torch.no_grad():
    h = model._shared_step(batch, infer=True)["h"].cpu().numpy()

h_c = h - h.mean(axis=0, keepdims=True)
norms = np.linalg.norm(h_c, axis=1, keepdims=True); norms[norms == 0] = 1.0
h_norm = h_c / norms
sim = h_norm @ h_norm.T

# per-voice, time-ordered notes so we can compute "interval to previous note
# in the same voice" for every note
notes_by_part = {}
for m in piece_dict["measures"]:
    m_start = float(m["start"])
    for n in m["notes"]:
        part = n.get("part", 0)
        abs_start = m_start + float(n["start"])
        notes_by_part.setdefault(part, []).append((abs_start, n["midi_idx"], n["pitch"]))
for part in notes_by_part:
    notes_by_part[part].sort()

interval_to_prev = {}  # midi_idx -> abs interval to previous note in its own voice
for part, seq in notes_by_part.items():
    for i in range(1, len(seq)):
        _, idx, pitch = seq[i]
        _, _, prev_pitch = seq[i - 1]
        interval_to_prev[idx] = abs(pitch - prev_pitch)

row_of = {idx: row for row, idx in enumerate(midi_idx_list)}

motif1_rows = [row_of[idx] for idx, labels in note_to_motif.items() if 1 in labels and idx in row_of]
other_step_rows = [row_of[idx] for idx in interval_to_prev
                   if idx in row_of and interval_to_prev[idx] <= STEP_THRESHOLD
                   and 1 not in note_to_motif.get(idx, [])]
other_leap_rows = [row_of[idx] for idx in interval_to_prev
                   if idx in row_of and interval_to_prev[idx] >= LEAP_THRESHOLD
                   and 1 not in note_to_motif.get(idx, [])]

print(f"motif-1 notes: {len(motif1_rows)}")
print(f"other stepwise (non-motif-1) notes: {len(other_step_rows)}")
print(f"other leap-heavy (non-motif-1) notes: {len(other_leap_rows)}")

def mean_cross_sim(rows_a, rows_b):
    vals = [sim[i, j] for i in rows_a for j in rows_b if i != j]
    return np.mean(vals), np.std(vals), len(vals)

m_step, s_step, n_step = mean_cross_sim(motif1_rows, other_step_rows)
m_leap, s_leap, n_leap = mean_cross_sim(motif1_rows, other_leap_rows)
m_self, s_self, n_self = mean_cross_sim(motif1_rows, motif1_rows)

print(f"\nmotif-1 <-> motif-1 (self, upper bound):      {m_self:.4f} +/- {s_self:.4f} (n={n_self})")
print(f"motif-1 <-> other STEPWISE (non-motif-1):     {m_step:.4f} +/- {s_step:.4f} (n={n_step})")
print(f"motif-1 <-> other LEAP-heavy (non-motif-1):   {m_leap:.4f} +/- {s_leap:.4f} (n={n_leap})")
print(f"\ndifference (stepwise - leap): {m_step - m_leap:+.4f}")
print("(a large positive difference supports the conflation hypothesis --")
print(" motif-1 looks more similar to generic stepwise material than to leap")
print(" material, regardless of true identity)")
