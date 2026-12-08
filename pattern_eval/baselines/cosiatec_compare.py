#!/usr/bin/env python3
"""
COSIATEC-variant pattern discovery, scored the SAME way as the Otsu
fixed-window comparison (ARI, pairwise F1, macro F1, Establishment/Occurrence/
Three-layer). Reuses urpattern_cosiatec.py's own pipeline (make_atomic_grid,
build_span_table, seed_pairs, grow_pair, aggregate_pattern_classes,
greedy_select) unchanged, but scores EVERY atomic grid unit, not just ones
claimed by a selected pattern. greedy_select only keeps patterns with >=2
occurrences (its compression score is 0 otherwise), so unclaimed units --
material COSIATEC found no repetition for -- would otherwise be silently
dropped from scoring entirely, inflating its apparent accuracy relative to
fixed/sliding-window clustering, which assigns every window some cluster
(even a singleton one) and gets penalized accordingly. Each unclaimed unit
here gets its own unique singleton cluster id instead, so it counts as a
miss against whatever true motif it belongs to, same as it would under the
other three methods. Concatenated voice handling (matching "Fixed"'s own
concatenated run and every other row in the Clustering Algorithm table) --
NOT blended, which caps ARI/F1 for genuinely polyphonic pieces regardless of
segmentation strategy. Runs across the full 26-piece qualifying set.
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
from urpattern_cosiatec import (
    make_atomic_grid, build_span_table, center_table, seed_pairs, grow_pair,
    aggregate_pattern_classes, greedy_select,
)
from urpattern_boundary_refine import build_merged_snippet
from qualifying_pieces import QUALIFYING_26

PRETRAIN_CKPT = _os.path.join(_P.PRETRAIN_HOME, "graph_edge_pretrain_dpitch_fixed/epoch27-step73927-val_loss2.5640.ckpt")
V19_CKPT = _P.run_path("40songs_1bar_v19/backbone_finetuned.ckpt")
DPITCH_CFG = _os.path.join(_P.PRETRAIN_HOME, "graph_edge_pretrain_dpitch_fixed/config.yaml")

BACKBONES = [("PRETRAIN", PRETRAIN_CKPT), ("v19 fine-tuned", V19_CKPT)]

UNIT_BEATS = 1.0
MAX_LEN = 8
MIN_FRACTION = 0.3


def ground_truth_label_for_snippet(snippet, note_to_motif, min_fraction=0.3):
    part_motifs = U.dominant_motifs_per_part(snippet, note_to_motif, min_fraction=min_fraction)
    combined = set()
    for s in part_motifs.values():
        combined |= s
    return combined


def run_one(piece, model):
    piece_dict = U.load_piece(piece)
    piece_dict = U.drop_pickup_measure(piece_dict)
    note_to_motif = U.load_annotations(piece)
    concat_dict, provenance, note_provenance, voice_shift = concatenate_parts(piece_dict)

    window_starts = make_atomic_grid(concat_dict, UNIT_BEATS)
    n = len(window_starts)
    if n < 2:
        print("  not enough windows, skipping")
        return

    table = build_span_table(model, concat_dict, window_starts, UNIT_BEATS, MAX_LEN, embed_pad=0.0)
    table = center_table(table)

    # index into table[(i,1)] where it exists; not every atomic unit is
    # guaranteed a length-1 embedding (e.g. empty/silent units), so track
    # which original indices survive for Gap's pairwise comparison below.
    len1_idx = [i for i in range(n) if (i, 1) in table]
    length1 = np.array([table[(i, 1)] for i in len1_idx])
    threshold = U.auto_threshold(U.cosine_sim_matrix(length1))

    pairs = seed_pairs(table, n, threshold)
    grown = [(i, j, grow_pair(table, i, j, n, MAX_LEN, threshold)) for i, j, _ in pairs]
    classes = aggregate_pattern_classes(table, grown, threshold)
    selected = greedy_select(classes, n, min_len=1)
    print(f"  {len(selected)} patterns selected by greedy compression")

    # assign every atomic unit a cluster: selected pattern's pid if claimed,
    # else its own unique singleton id
    cluster_of_unit = [None] * n
    for pid, c in enumerate(selected):
        for s in c["starts"]:
            for offset in range(c["length"]):
                if s + offset < n:
                    cluster_of_unit[s + offset] = pid
    next_singleton = len(selected)
    for i in range(n):
        if cluster_of_unit[i] is None:
            cluster_of_unit[i] = next_singleton
            next_singleton += 1
    n_claimed = sum(1 for c in cluster_of_unit if c < len(selected))
    print(f"  {n_claimed}/{n} atomic units claimed by a selected pattern "
          f"({n - n_claimed} scored as their own singleton cluster)")

    window_snippets = [build_merged_snippet(concat_dict, window_starts[i], window_starts[i] + UNIT_BEATS)
                       for i in range(n)]
    label_sets = [ground_truth_label_for_snippet(snippet, note_to_motif, min_fraction=MIN_FRACTION)
                  for snippet in window_snippets]
    n_labeled = sum(1 for s in label_sets if s)
    print(f"  {n_labeled}/{n} units have a ground-truth label")

    # Gap = intra-motif minus inter-motif cosine similarity, restricted to
    # units with a length-1 embedding (len1_idx), same convention as
    # urpattern_eval.evaluate(): two units are "intra" if their label sets
    # intersect.
    len1_centered = length1 - length1.mean(axis=0)
    len1_sim = U.cosine_sim_matrix(len1_centered)
    intra_sims, inter_sims = [], []
    for a, i in enumerate(len1_idx):
        for b, j in enumerate(len1_idx):
            if b <= a:
                continue
            if not label_sets[i] or not label_sets[j]:
                continue
            if label_sets[i] & label_sets[j]:
                intra_sims.append(len1_sim[a, b])
            else:
                inter_sims.append(len1_sim[a, b])
    gap = (np.mean(intra_sims) - np.mean(inter_sims)) if intra_sims and inter_sims else float("nan")

    pw = U.pairwise_classification_metrics_multilabel(label_sets, cluster_of_unit, list(range(n)))

    single_idx = [i for i, s in enumerate(label_sets) if len(s) == 1]
    true_single = [next(iter(label_sets[i])) for i in single_idx]
    pred_single = [cluster_of_unit[i] for i in single_idx]
    ari = U.adjusted_rand_score(true_single, pred_single) if len(single_idx) >= 2 else float("nan")
    _, macro = U.macro_cluster_classification_metrics(true_single, pred_single)

    # est_occ_thr_metrics wants the ORIGINAL (non-concatenated) piece_dict --
    # its _note_lookup recovers true onset/pitch via midi_idx regardless of
    # the window snippets' own synthetic concatenated-timeline positions.
    eot = U.est_occ_thr_metrics(piece_dict, piece, window_snippets, cluster_of_unit)

    print(f"  ARI={ari:+.4f}  Gap={gap:+.4f}  Pairwise F1={pw['f1']:.4f}  Macro F1={macro['f1']:.4f}  "
          f"(n_single_labeled={len(single_idx)})")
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
            print(f"\n{'='*70}\n{piece}, cosiatec {UNIT_BEATS}beat units -- {backbone_label}\n{'='*70}")
            try:
                run_one(piece, model)
            except Exception as e:
                print(f"  !!! FAILED: {piece} ({e})")
        del model


if __name__ == "__main__":
    main()
