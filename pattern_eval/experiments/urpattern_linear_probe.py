#!/usr/bin/env python3
"""
urpattern_linear_probe.py

Supervised LinearSVC pattern-probe evaluation, matching the methodology
described for the connor_contribution PatternGraph motif pipeline (frozen
pretrained encoder reported at 0.851 mean acc, "beating MuPT/MusicBERT and
matching/exceeding RAModel step embeddings"): full piece -> GNN -> per-event
(per-note) embeddings -> pool by annotated span -> LinearSVC classification
-- per piece here (each piece is its own small classification problem: "does
this occurrence's embedding predict which of THIS piece's own motifs it
is", k-fold cross-validated over that piece's own labeled spans), then
averaged into one mean accuracy across pieces.

This is a SEPARATE, complementary evaluation to the unsupervised clustering
pipeline (urpattern_eval.py, motif_multiscale.py, urpattern_boundary_refine.py)
-- a linear probe needs labels to fit against, so it can't be the actual
motif-DISCOVERY tool (see conversation: the real deliverable is finding
patterns in UNLABELED music). This exists to answer a narrower question:
is our representation actually behind Connor's, or was the earlier apparent
gap mostly an artifact of comparing his supervised probe accuracy against
our unsupervised clustering F1 -- not the same kind of number at all.

Usage:
    python urpattern_linear_probe.py \
        --ckpt ~/contrastive/runs/40songs_1bar_v12/backbone_finetuned.ckpt \
        --out-dir ~/analysis_out/pattern_recognition/urpattern_linear_probe
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import os
import sys
import json
import gc
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import urpattern_eval as U
import motif_multiscale as MM

from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold, cross_val_score, LeaveOneOut

PIECES = [
    "Bach-CelloSuite1-3Courante", "Bach-Invention1", "Bach-Invention11",
    "Bach-wtc2f02", "Bach-wtc2f05", "Bach-wtc2f15", "Bach-wtc2f16", "Bach-wtc2f23",
    "Beethoven-quartet14-1", "Beethoven-quartet14-7", "Beethoven-quartet15-2",
    "Brahms-SQ1-2", "Brahms-SQ1-3", "Byrd-Ave_verum_corpus", "Byrd-Ne-Irascaris-Domine",
    "Corelli-op3-1-2", "Corelli-op3-2-4", "Corelli-op3-3-3", "Corelli-op3-3-4",
    "Corelli-op3-4-2", "Debussy-Syrinx", "Dufay-nuper_rosarum_flores(half)",
    "Haydn-op76n2-01", "haydn-op77n1-03", "Hindemith-KleineKammermusik",
    "Hindemith-KleineKammermusik-2", "Hindemith-LudusTonalis-1-arr",
    "Josquin-El_grillo", "Josquin-Missa_Pange_Lingua_I(half)", "Monteverdi-coppini3",
    "Mozart-ClarinetQuintet-K581-3", "Mozart-K465-SQ19-1", "Mozart-K465-SQ19-3",
    "Prokofiev-VisionFugitives-3", "Purcell-Chacony-Z730", "Ravel-SQ-1",
    "Schoenberg-op25-prelude", "Schubert-Trio", "Scriabin-op11no1",
    "Tchaikovsky-Serenade-1-exp",
]


def whole_piece_note_embeddings(model, piece_dict):
    """Full piece -> GNN -> per-note embeddings, ONE forward pass (matches
    "every note's embedding is contextualized by the whole piece"). Reuses
    motif_multiscale's own per-note embedding machinery
    (embed_windows_with_notes) with a single synthetic window covering the
    piece's ENTIRE extent -- sounding-note membership over that span is
    just "every note in the piece". Returns (note_embs, note_onsets) dicts
    keyed by midi_idx, or ({}, {}) if the piece has no notes."""
    onsets = []
    for m in piece_dict["measures"]:
        m_start = float(m["start"])
        for n in m["notes"]:
            onsets.append(m_start + float(n["start"]))
    if not onsets:
        return {}, {}
    start, end = min(onsets), max(onsets) + 1e-6

    notes = []
    for m in piece_dict["measures"]:
        for n in m["notes"]:
            notes.append({k: v for k, v in n.items()})
    synthetic_measure = {"start": start, "dur": end - start, "num": 0, "notes": notes}
    snippet = {"name": piece_dict["name"], "metadata": {"beat_len": end - start, "t_start": start},
               "measures": [synthetic_measure]}

    embedded = MM.embed_windows_with_notes(model, piece_dict, [("whole", snippet)], pad_beats=0.0)
    if not embedded:
        return {}, {}
    return embedded[0]["note_embs"], embedded[0]["note_onsets"]


def pool_by_span(note_embs, note_onsets, true_runs):
    """One row per annotated span-OCCURRENCE (not per unique label) -- each
    occurrence of a motif is its own sample, features = mean-pooled
    per-note embedding of the notes whose onset falls in [start, end),
    label = that occurrence's motif id. Returns (X [n, D], y [n])."""
    X, y = [], []
    for start, end, label in true_runs:
        idxs = [idx for idx, t in note_onsets.items() if start <= t < end]
        if not idxs:
            continue
        vecs = np.array([note_embs[idx] for idx in idxs])
        X.append(vecs.mean(axis=0))
        y.append(label)
    if not X:
        return np.zeros((0, 0)), np.zeros((0,))
    return np.array(X), np.array(y)


def probe_piece(X, y, seed=0):
    """k-fold (or leave-one-out for small classes) cross-validated LinearSVC
    accuracy over one piece's own labeled span-occurrences. Returns None if
    there aren't at least 2 classes with >= 2 samples each (can't
    cross-validate meaningfully)."""
    labels, counts = np.unique(y, return_counts=True)
    keep = labels[counts >= 2]
    if len(keep) < 2:
        return None
    mask = np.isin(y, keep)
    X, y = X[mask], y[mask]

    min_count = counts[np.isin(labels, keep)].min()
    n_splits = min(5, int(min_count))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed) if n_splits >= 2 else LeaveOneOut()
    clf = LinearSVC(max_iter=5000)
    try:
        scores = cross_val_score(clf, X, y, cv=cv)
    except Exception as e:
        print(f"    [probe] skipped ({e})")
        return None
    return float(scores.mean()), len(y), len(keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ckpt-label", default=None)
    ap.add_argument("--out-dir", default=_os.path.join(_P.HOME_ANALYSIS_OUT, "pattern_recognition/urpattern_linear_probe"))
    ap.add_argument("--pieces", nargs="+", default=None, help="override the default piece list")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_label = args.ckpt_label or os.path.basename(os.path.dirname(os.path.abspath(args.ckpt)))
    model = U.load_model(args.ckpt)

    pieces = args.pieces or PIECES
    per_piece = {}
    for piece_name in pieces:
        # whole try/for-else-less body wrapped in finally so cleanup runs
        # on EVERY exit path (early continues included) -- OOM'd twice
        # (16G, then 32G) at the identical spot (right after
        # Haydn-op76n2-01, even though the next piece is smaller), the
        # signature of something not being released promptly rather than
        # one piece being too big. get_embedding/embed_windows_with_notes
        # already use torch.no_grad, so it isn't an accumulating autograd
        # graph -- cheapest next thing to rule out is plain Python
        # references outliving the iteration they belong to.
        # pre-bind to None so the `del` block in finally is always valid,
        # regardless of which continue (if any) fired above it.
        piece_dict = note_to_motif = true_runs = None
        note_embs = note_onsets = X = y = None
        try:
            try:
                piece_dict = U.load_piece(piece_name)
                piece_dict = U.drop_pickup_measure(piece_dict)
                note_to_motif = U.load_annotations(piece_name)
                true_runs = U.true_motif_runs(piece_dict, note_to_motif)
            except Exception as e:
                print(f"  [{piece_name}] skipped -- couldn't load ({e})")
                continue

            note_embs, note_onsets = whole_piece_note_embeddings(model, piece_dict)
            if not note_embs:
                print(f"  [{piece_name}] skipped -- no notes/embeddings")
                continue

            X, y = pool_by_span(note_embs, note_onsets, true_runs)
            result = probe_piece(X, y) if len(X) else None
            if result is None:
                print(f"  [{piece_name}] skipped -- not enough labeled spans/classes for CV")
                continue
            acc, n_samples, n_classes = result
            per_piece[piece_name] = {"acc": acc, "n_samples": n_samples, "n_classes": n_classes}
            print(f"  [{piece_name}] acc={acc:.3f}  (n={n_samples}, classes={n_classes})", flush=True)
        finally:
            del piece_dict, note_to_motif, true_runs, note_embs, note_onsets, X, y
            gc.collect()

    accs = [v["acc"] for v in per_piece.values()]
    mean_acc = float(np.mean(accs)) if accs else float("nan")
    print(f"\n  mean acc across {len(accs)}/{len(pieces)} pieces: {mean_acc:.3f}")

    out_json = os.path.join(args.out_dir, f"linear_probe_{ckpt_label}.json")
    with open(out_json, "w") as f:
        json.dump({"ckpt": args.ckpt, "ckpt_label": ckpt_label, "mean_acc": mean_acc,
                    "n_pieces_scored": len(accs), "n_pieces_total": len(pieces),
                    "per_piece": per_piece}, f, indent=2)
    print(f"  Saved -> {out_json}")


if __name__ == "__main__":
    main()
