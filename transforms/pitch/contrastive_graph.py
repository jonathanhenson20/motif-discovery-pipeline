import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import random
import sys
import os
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch, Data

sys.path.insert(0, _P.LEGACY_TRANSFORMATIONS)
from pitch_transforms import sp_pt, ci, retrograde, pa, pa_tt, di

# Transforms that don't need a key — always available.
# (di_simple / pa_tt_simple removed entirely 2026-07-14; ci is the exact,
# key-free inversion that replaces the twin-swap approximations.)
_TRANSFORMS_NO_KEY = ["sp_pt", "ci", "retrograde", "pa"]
# Additional transforms available when key signature is known
_TRANSFORMS_WITH_KEY = ["di", "pa_tt"]


def _random_pitch_transform(pitches: list, key_signature=None) -> list:
    pool = _TRANSFORMS_NO_KEY + (_TRANSFORMS_WITH_KEY if key_signature is not None else [])
    name = random.choice(pool)

    if name == "sp_pt":
        k = random.choice([x for x in range(-12, 13) if x != 0])
        return sp_pt(pitches, k)
    elif name == "ci":
        return ci(pitches)
    elif name == "retrograde":
        return retrograde(pitches)
    elif name == "pa":
        return pa(pitches, max_deviation=2)
    elif name == "di":
        result = di(pitches, key_signature=key_signature)
        return result if result is not None else ci(pitches)
    elif name == "pa_tt":
        n = random.choice([-2, -1, 1, 2])
        result = pa_tt(pitches, key_signature=key_signature, n=n)
        if result is not None:
            return result
        k = random.choice([x for x in range(-12, 13) if x != 0])
        return sp_pt(pitches, k)


def _make_positive(data: Data) -> Data:
    pitches = data.pitch.tolist()
    key_sig = getattr(data, "key_signature", -1)
    if key_sig < 0:
        key_sig = None
    new_pitches = _random_pitch_transform(pitches, key_signature=key_sig)
    positive = data.clone()
    positive.pitch = torch.tensor(new_pitches, dtype=data.pitch.dtype)
    if hasattr(data, "tgt_pitch"):
        positive.tgt_pitch = positive.pitch.clone()
    return positive


class ContrastiveGraphDataset(Dataset):
    """
    Wraps a MidiGraphDataset and returns (anchor, positive) pairs.
    The positive is the anchor with a random pitch transformation applied.
    """
    def __init__(self, base_dataset):
        self.base = base_dataset

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        anchor = self.base[idx]
        positive = _make_positive(anchor)
        return anchor, positive


def contrastive_collate(batch):
    """Collate a list of (anchor, positive) pairs into two Batch objects."""
    anchors, positives = zip(*batch)
    return Batch.from_data_list(list(anchors)), Batch.from_data_list(list(positives))
