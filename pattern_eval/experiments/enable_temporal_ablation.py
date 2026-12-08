"""
enable_temporal ablation: Debussy-Syrinx, Bach-CelloSuite1-3Courante (both
single-part, so these two isolate enable_temporal's effect on ordinary
monophonic material -- separate from the cross-voice question, since with
only one part there's nothing for it to leak across in the first place), and
Bach-Invention1 (2 parts -- here enable_temporal CAN leak cross-voice info,
since unlike enable_vertical/enable_chain it doesn't check same_part, so this
piece specifically tests whether that leak helps or hurts).

Runs note-level (whole-piece, no pooling) AND window-level (1-bar, 1-beat,
attention-pooled -- same as the main urpattern_eval.py pipeline) for both
enable_temporal=True (default) and enable_temporal=False.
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

from urpattern_eval import (
    load_model, load_pool, load_piece, load_annotations, DEVICE,
    auto_threshold, cluster_windows, pool_embedding,
    pairwise_classification_metrics, macro_cluster_classification_metrics,
    retrieval_metrics, make_windows, make_beat_windows,
)
from sklearn.metrics import adjusted_rand_score

CKPT = _P.run_path("40songs_1bar_v19/backbone_finetuned.ckpt")
CFG = _os.path.join(_P.PRETRAIN_HOME, "graph_edge_pretrain_dpitch_fixed/config.yaml")
PIECES = ["Debussy-Syrinx", "Bach-CelloSuite1-3Courante", "Bach-Invention1"]


def build_graph(piece_dict, enable_temporal, max_dt=16):
    piece = Piece.from_dict(piece_dict)

    class _Single:
        pieces = None
        def __len__(self): return 1
        def __getitem__(self, _):
            return MidiDataset.collect_notes(MidiDataset, self.pieces[0].measures, self.pieces[0].name)

    ds = _Single()
    ds.pieces = [piece]
    graph_ds = MidiGraphDataset(base_dataset=ds, p_mask_pitch=0.0, p_mask_dur=0.0,
                                 p_mask_pos=0.0, enable_temporal=enable_temporal, max_dt=max_dt)
    if len(graph_ds) == 0:
        return None
    return graph_ds[0]


def score(true_labels, cluster_labels, tag):
    ari = adjusted_rand_score(true_labels, cluster_labels)
    pw = pairwise_classification_metrics(true_labels, cluster_labels)
    macro_rows, macro = macro_cluster_classification_metrics(true_labels, cluster_labels)
    retr_rows, n_discovered, k_true = retrieval_metrics(true_labels, cluster_labels)
    print(f"  [{tag}] ARI={ari:+.4f} Pairwise F1={pw['f1']:.4f} "
          f"Macro F1={macro['f1']:.4f} Top-{k_true}={n_discovered}/{k_true}")


def run_note_level(model, piece_name, enable_temporal, max_dt=16, tag=None):
    piece_dict = load_piece(piece_name)
    note_to_motif = load_annotations(piece_name)
    data = build_graph(piece_dict, enable_temporal, max_dt=max_dt)
    if data is None:
        print("  no notes")
        return
    midi_idx_list = data.midi_idx.tolist()
    batch = Batch.from_data_list([data]).to(DEVICE)
    with torch.no_grad():
        h = model._shared_step(batch, infer=True)["h"].cpu().numpy()

    h_c = h - h.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(h_c, axis=1, keepdims=True); norms[norms == 0] = 1.0
    h_norm = h_c / norms
    sim = h_norm @ h_norm.T

    row_labels = [set(note_to_motif.get(idx, [])) for idx in midi_idx_list]
    single_label_rows = [i for i, s in enumerate(row_labels) if len(s) == 1]
    sub_sim = sim[np.ix_(single_label_rows, single_label_rows)]
    true_labels = [next(iter(row_labels[i])) for i in single_label_rows]

    threshold = auto_threshold(sub_sim)
    cluster_labels = cluster_windows(sub_sim, threshold)
    label = tag or f"note-level, enable_temporal={enable_temporal}, max_dt={max_dt}"
    score(true_labels, cluster_labels, label)


def run_window_level(model, pool, piece_name, enable_temporal, beat_len=None, bar_len=None):
    piece_dict = load_piece(piece_name)
    note_to_motif = load_annotations(piece_name)
    if beat_len is not None:
        windows = make_beat_windows(piece_dict, beat_len=beat_len)
        tag_prefix = f"{beat_len}beat"
    else:
        windows = make_windows(piece_dict, bar_len=bar_len)
        tag_prefix = f"{bar_len}bar"
    if not windows:
        print("  no windows")
        return

    embeddings, true_labels = [], []
    for tag, snippet in windows:
        data = build_graph(snippet, enable_temporal)
        if data is None:
            continue
        batch = Batch.from_data_list([data]).to(DEVICE)
        with torch.no_grad():
            h = model._shared_step(batch, infer=True)["h"]
        emb = pool_embedding(h, pool).cpu().numpy()

        counts = {}
        total = 0
        for m in snippet["measures"]:
            for n in m["notes"]:
                total += 1
                for label in note_to_motif.get(n["midi_idx"], []):
                    counts[label] = counts.get(label, 0) + 1
        if not counts or total == 0:
            continue
        best_label = max(counts, key=counts.get)
        if counts[best_label] / total < 0.3:
            continue
        embeddings.append(emb)
        true_labels.append(best_label)

    if len(embeddings) < 3:
        print(f"  [{tag_prefix}, enable_temporal={enable_temporal}] too few labeled windows ({len(embeddings)})")
        return

    emb = np.stack(embeddings)
    emb_c = emb - emb.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(emb_c, axis=1, keepdims=True); norms[norms == 0] = 1.0
    emb_norm = emb_c / norms
    sim = emb_norm @ emb_norm.T

    threshold = auto_threshold(sim)
    cluster_labels = cluster_windows(sim, threshold)
    score(true_labels, cluster_labels, f"{tag_prefix}, enable_temporal={enable_temporal}")


model = load_model(CKPT, CFG)
pool = load_pool(CKPT)

for piece in PIECES:
    print(f"\n{'='*60}\n{piece}\n{'='*60}")
    for et in (True, False):
        run_note_level(model, piece, et)
    for et in (True, False):
        run_window_level(model, pool, piece, et, bar_len=1)
    for et in (True, False):
        run_window_level(model, pool, piece, et, beat_len=1.0)

# max_dt sweep (note-level only, enable_temporal=True throughout -- 12 pos-bins
# = 1 beat, so max_dt=12 -> 1 beat reach, 16 (default) -> ~1.33 beats,
# 24 -> 2 beats) -- only meaningful for Bach-Invention1, the one piece where
# enable_temporal showed any effect at all.
print(f"\n{'='*60}\nBach-Invention1 max_dt sweep (note-level)\n{'='*60}")
for max_dt in (12, 16, 24):
    run_note_level(model, "Bach-Invention1", True, max_dt=max_dt,
                   tag=f"note-level, max_dt={max_dt} ({max_dt/12:.2f} beats)")
