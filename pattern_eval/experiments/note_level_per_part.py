"""
Per-NOTE motif-discovery metrics, but with verticality removed: each part is
encoded as its OWN separate graph (no cross-part edges of any kind -- not
just no vertical edges, but no enable_temporal leakage either, since that
edge type isn't part-restricted), matching the model's actual training
distribution (every training window was single-voice). Per-note embeddings
from every part are then pooled back into ONE combined set for clustering,
so cross-voice/cross-time motif recurrence (e.g. voice 2 restating a motif
voice 1 introduced earlier) is still fully detectable at the clustering
stage -- only the ENCODING is part-isolated, not the comparison.
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import sys
# (repo code folders are on sys.path via paths.add_code_paths())
import copy
import numpy as np
import torch
from torch_geometric.data import Batch
from ramodel.datasets.midi_graph import MidiGraphDataset
from ramodel.datasets.midi import MidiDataset, Piece

from urpattern_eval import (
    load_model, load_piece, load_annotations, DEVICE,
    auto_threshold, cluster_windows,
    pairwise_classification_metrics, macro_cluster_classification_metrics,
    retrieval_metrics,
)
from sklearn.metrics import adjusted_rand_score

CKPT = _P.run_path("40songs_1bar_v19/backbone_finetuned.ckpt")
CFG = _os.path.join(_P.PRETRAIN_HOME, "graph_edge_pretrain_dpitch_fixed/config.yaml")


def encode_piece(model, piece_dict):
    """Whole-piece encode (all parts pooled into one graph, as before) --
    returns {midi_idx: embedding_row}."""
    piece = Piece.from_dict(piece_dict)

    class _Single:
        pieces = None
        def __len__(self): return 1
        def __getitem__(self, _):
            return MidiDataset.collect_notes(MidiDataset, self.pieces[0].measures, self.pieces[0].name)

    ds = _Single()
    ds.pieces = [piece]
    graph_ds = MidiGraphDataset(base_dataset=ds, p_mask_pitch=0.0, p_mask_dur=0.0, p_mask_pos=0.0)
    if len(graph_ds) == 0:
        return {}
    data = graph_ds[0]
    midi_idx_list = data.midi_idx.tolist()
    batch = Batch.from_data_list([data]).to(DEVICE)
    with torch.no_grad():
        out = model._shared_step(batch, infer=True)
        h = out["h"].cpu().numpy()
    return {idx: h[row] for row, idx in enumerate(midi_idx_list)}


def subset_to_part(piece_dict, part_id):
    """New piece_dict with only one part's notes (measures/timing kept
    intact, other parts' notes dropped) -- so that part's graph has zero
    edges to any other voice, guaranteeing no cross-part leakage regardless
    of which edge type (vertical, temporal, chain) might otherwise connect
    them."""
    sub = copy.deepcopy(piece_dict)
    for m in sub["measures"]:
        m["notes"] = [n for n in m["notes"] if n.get("part", 0) == part_id]
    return sub


def run(model, piece_name):
    piece_dict = load_piece(piece_name)
    note_to_motif = load_annotations(piece_name)

    parts = sorted({n.get("part", 0) for m in piece_dict["measures"] for n in m["notes"]})
    print(f"\n{'='*60}\n{piece_name}  (parts: {parts})\n{'='*60}")

    combined_h = {}
    for pid in parts:
        sub_piece = subset_to_part(piece_dict, pid)
        combined_h.update(encode_piece(model, sub_piece))

    midi_idx_list = sorted(combined_h.keys())
    h = np.stack([combined_h[idx] for idx in midi_idx_list])
    print(f"Total notes encoded (all parts, separately): {h.shape[0]}")

    h_centered = h - h.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(h_centered, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    h_norm = h_centered / norms

    row_labels = [set(note_to_motif.get(idx, [])) for idx in midi_idx_list]
    single_label_rows = [i for i, s in enumerate(row_labels) if len(s) == 1]
    print(f"Annotated notes: {sum(1 for s in row_labels if s)} / {len(row_labels)} "
          f"(single-label usable for ARI/etc: {len(single_label_rows)})")

    sim_full = h_norm @ h_norm.T

    annotated_rows = [i for i, s in enumerate(row_labels) if s]
    intra, inter = [], []
    for a in range(len(annotated_rows)):
        for b in range(a + 1, len(annotated_rows)):
            i, j = annotated_rows[a], annotated_rows[b]
            s = sim_full[i, j]
            (intra if row_labels[i] & row_labels[j] else inter).append(s)
    intra, inter = np.array(intra), np.array(inter)
    print(f"  Intra-motif sim: {intra.mean():.4f} +/- {intra.std():.4f} (n={len(intra)})")
    print(f"  Inter-motif sim: {inter.mean():.4f} +/- {inter.std():.4f} (n={len(inter)})")
    print(f"  Gap: {intra.mean()-inter.mean():+.4f}")

    sub_sim = sim_full[np.ix_(single_label_rows, single_label_rows)]
    true_labels = [next(iter(row_labels[i])) for i in single_label_rows]

    threshold = auto_threshold(sub_sim)
    cluster_labels = cluster_windows(sub_sim, threshold)

    ari = adjusted_rand_score(true_labels, cluster_labels)
    pw = pairwise_classification_metrics(true_labels, cluster_labels)
    macro_rows, macro = macro_cluster_classification_metrics(true_labels, cluster_labels)
    retr_rows, n_discovered, k_true = retrieval_metrics(true_labels, cluster_labels)

    print(f"\n  threshold(auto)={threshold:.4f}  n_clusters={len(set(cluster_labels))}")
    print(f"  ARI: {ari:+.4f}")
    print(f"  Pairwise precision={pw['precision']:.4f} recall={pw['recall']:.4f} F1={pw['f1']:.4f}")
    print(f"  Macro precision={macro['precision']:.4f} recall={macro['recall']:.4f} F1={macro['f1']:.4f}")
    print(f"  Top-{k_true} retrieval: {n_discovered}/{k_true} true motifs discovered")


model = load_model(CKPT, CFG)
for piece in ["Debussy-Syrinx", "Bach-CelloSuite1-3Courante", "Bach-Invention1"]:
    run(model, piece)
