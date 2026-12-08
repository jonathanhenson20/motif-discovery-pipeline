#!/usr/bin/env python3
"""
Sliding-window hierarchical clustering, scored the SAME way as the existing
Otsu fixed-window comparison (ARI, pairwise F1, macro F1, Establishment/
Occurrence/Three-layer via mir_eval.pattern), so it's directly comparable.
Fixed windows use hop_beats == width_beats (non-overlapping, 1.0 beat);
sliding uses hop_beats < width_beats (overlapping, 1.0-beat width / 0.5-beat
hop), the only difference between the two rows in the Clustering Algorithm
table. Concatenated voice handling (Section~subsec:polyphony), matching
"Fixed"'s own concatenated run and every other row in that table -- NOT
blended, which caps ARI/F1 for genuinely polyphonic pieces regardless of
segmentation strategy and would confound the comparison this table exists
to make. Runs across the full 26-piece qualifying set.
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import sys
# (repo code folders are on sys.path via paths.add_code_paths())
import numpy as np
import urpattern_eval as U
from urpattern_eval_concatenated import concatenate_parts
from motif_multiscale import make_sliding_windows, embed_windows_with_notes
from qualifying_pieces import QUALIFYING_26

PRETRAIN_CKPT = _os.path.join(_P.PRETRAIN_HOME, "graph_edge_pretrain_dpitch_fixed/epoch27-step73927-val_loss2.5640.ckpt")
V19_CKPT = _P.run_path("40songs_1bar_v19/backbone_finetuned.ckpt")
DPITCH_CFG = _os.path.join(_P.PRETRAIN_HOME, "graph_edge_pretrain_dpitch_fixed/config.yaml")

BACKBONES = [("PRETRAIN", PRETRAIN_CKPT), ("v19 fine-tuned", V19_CKPT)]

WIDTH_BEATS = 1.0
HOP_BEATS = 0.5  # sliding: half-window hop
MIN_FRACTION = 0.3


def run_one(piece, model):
    piece_dict = U.load_piece(piece)
    piece_dict = U.drop_pickup_measure(piece_dict)
    note_to_motif = U.load_annotations(piece)
    concat_dict, provenance, note_provenance, voice_shift = concatenate_parts(piece_dict)

    windows = make_sliding_windows(concat_dict, WIDTH_BEATS, HOP_BEATS)
    snippet_by_tag = {tag: snippet for tag, snippet in windows}
    embedded = embed_windows_with_notes(model, concat_dict, windows, pad_beats=4.0)
    n = len(embedded)
    print(f"  n_windows={n}")

    # aligned 1:1 with `embedded` (NOT the original `windows` list --
    # embed_windows_with_notes silently drops windows with no encodable
    # notes, so building label_sets/window_snippets from the original list
    # risks a silent index misalignment if that ever happens; matching by
    # tag guarantees correctness).
    window_snippets = [snippet_by_tag[w["tag"]] for w in embedded]
    label_sets = []
    for snippet in window_snippets:
        part_motifs = U.dominant_motifs_per_part(snippet, note_to_motif, min_fraction=MIN_FRACTION)
        combined = set()
        for s in part_motifs.values():
            combined |= s
        label_sets.append(combined)
    n_labeled = sum(1 for s in label_sets if s)
    print(f"  {n_labeled}/{n} windows have a ground-truth label")

    emb_matrix = np.array([w["mean_emb"] for w in embedded])
    centered = emb_matrix - emb_matrix.mean(axis=0)
    sim = U.cosine_sim_matrix(centered)

    threshold = U.auto_threshold(sim)
    labels_all = U.cluster_windows(sim, threshold)
    n_clusters = len(set(labels_all))

    # Gap = intra-motif minus inter-motif cosine similarity, same convention
    # as urpattern_eval.evaluate(): two windows are "intra" if their label
    # sets intersect (multi-label aware, same rule pairwise_classification_
    # metrics_multilabel already uses for this label representation).
    intra_sims, inter_sims = [], []
    for i in range(n):
        for j in range(i + 1, n):
            if not label_sets[i] or not label_sets[j]:
                continue
            if label_sets[i] & label_sets[j]:
                intra_sims.append(sim[i, j])
            else:
                inter_sims.append(sim[i, j])
    gap = (np.mean(intra_sims) - np.mean(inter_sims)) if intra_sims and inter_sims else float("nan")

    pw = U.pairwise_classification_metrics_multilabel(label_sets, list(labels_all), list(range(n)))

    single_idx = [i for i, s in enumerate(label_sets) if len(s) == 1]
    true_single = [next(iter(label_sets[i])) for i in single_idx]
    pred_single = [labels_all[i] for i in single_idx]
    ari = U.adjusted_rand_score(true_single, pred_single) if len(single_idx) >= 2 else float("nan")
    _, macro = U.macro_cluster_classification_metrics(true_single, pred_single)

    # est_occ_thr_metrics wants the ORIGINAL (non-concatenated) piece_dict --
    # its _note_lookup recovers true onset/pitch via midi_idx regardless of
    # the window snippets' own synthetic concatenated-timeline positions.
    eot = U.est_occ_thr_metrics(piece_dict, piece, window_snippets, list(labels_all))

    print(f"  n_clusters={n_clusters}  ARI={ari:+.4f}  Gap={gap:+.4f}  Pairwise F1={pw['f1']:.4f}  "
          f"Macro F1={macro['f1']:.4f}  (n_single_labeled={len(single_idx)})")
    if eot is not None:
        print(f"  Establishment: P={eot['establishment']['precision']:.4f} "
              f"R={eot['establishment']['recall']:.4f} F={eot['establishment']['f1']:.4f}")
        print(f"  Occurrence:    P={eot['occurrence']['precision']:.4f} "
              f"R={eot['occurrence']['recall']:.4f} F={eot['occurrence']['f1']:.4f}")
        print(f"  Three-layer:   P={eot['three_layer']['precision']:.4f} "
              f"R={eot['three_layer']['recall']:.4f} F={eot['three_layer']['f1']:.4f}")
    else:
        print("  Establishment/Occurrence/Three-layer: unavailable (no patterns on one side)")


def main():
    pieces = sys.argv[1:] if len(sys.argv) > 1 else QUALIFYING_26
    for backbone_label, ckpt in BACKBONES:
        print(f"\n{'#'*70}\nLoading backbone: {backbone_label}\n{'#'*70}")
        model = U.load_model(ckpt, DPITCH_CFG)
        for piece in pieces:
            print(f"\n{'='*70}\n{piece}, sliding {WIDTH_BEATS}beat/hop{HOP_BEATS} -- {backbone_label}\n{'='*70}")
            try:
                run_one(piece, model)
            except Exception as e:
                print(f"  !!! FAILED: {piece} ({e})")
        del model


if __name__ == "__main__":
    main()
