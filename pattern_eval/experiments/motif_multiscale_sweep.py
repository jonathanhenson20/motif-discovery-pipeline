"""
motif_multiscale_sweep.py

Measures real precision/recall/F1 for motif_multiscale.py's clustering
threshold methods (THRESHOLD_METHODS in motif_multiscale.py), instead of
eyeballing timeline plots, PLUS a comparability diagnostic against the
existing v9/v12 report methodology -- see the two metrics below.

Two separate metrics, on purpose (per-conversation: don't lose the
dominant_motifs_per_part axis just because it's the wrong ground truth for
scoring trimmed spans):

  1. gap diagnostic (compute_intra_inter_gap) -- the SAME
     dominant_motifs_per_part + evaluate() intra/inter-motif similarity gap
     methodology existing v9/v12 reports already use, computed once per
     piece on the 1-bar sounding-window embeddings (threshold-method-
     independent -- no clustering involved, so it isn't swept). Keeps this
     project's numbers comparable to prior report conventions, and keeps
     the part-aware (per-voice) axis dominant_motifs_per_part carries that
     true_motif_runs collapses away.
  2. occurrence-level precision/recall/F1 (occurrence_pairwise_prf) -- scores
     the FINAL aggregated (NMS + occlusion-trimmed, cross-scale-reconciled)
     occurrences against true_motif_runs, NOT dominant_motifs_per_part.
     Reason: dominant_motifs_per_part's ground truth label is itself
     window-grid-quantized (fractional-vote over an arbitrarily-positioned
     window -- see its own docstring next to true_motif_runs's). Scoring a
     method whose entire purpose is producing note-precise spans that escape
     the window grid against a window-grid-quantized label would penalize
     correct trimming as "wrong" for not matching the grid approximation.
     true_motif_runs's boundaries are cut directly from note-level
     annotation transitions, independent of any window grid, so it's the
     right ground truth for spans that are themselves grid-independent.
     Follows the same pairwise tp/fp/fn/tn -> precision/recall/F1 convention
     as urpattern_eval.pairwise_classification_metrics_multilabel.

Usage:
    python motif_multiscale_sweep.py \
        --ckpt ~/contrastive/runs/40songs_1bar_v12/backbone_finetuned.ckpt \
        --pieces Bach-Invention1,Bach-CelloSuite1-3Courante,Mozart-K465-SQ19-1 \
        --out-dir ~/analysis_out/pattern_recognition/multiscale_sweep
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import os
import sys
import csv
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import urpattern_eval as U
import motif_multiscale as MM

DEFAULT_PIECES = [
    "Bach-Invention1",                # monophonic-ish, 4/4
    "Bach-CelloSuite1-3Courante",     # monophonic, 3/4 (the piece that caught the bar-length bug)
    "Mozart-K465-SQ19-1",             # polyphonic quartet, meter CHANGE mid-piece
    "Debussy-Syrinx",                 # monophonic, freer rhythm
    "Corelli-op3-1-2",                # polyphonic trio sonata
]

DEFAULT_PERCENTILES = [60.0, 70.0, 75.0, 80.0, 85.0, 90.0, 95.0]
DEFAULT_FIXED_THRESHOLDS = [0.02, 0.05, 0.08, 0.10, 0.15]


# ---------------------------------------------------------------------------
# Metric 1: intra/inter-motif gap, same methodology as existing reports
# ---------------------------------------------------------------------------

def compute_intra_inter_gap(model, piece_dict, note_to_motif, bar_beats, pad_beats=4.0):
    """1-bar sounding-window intra/inter-motif similarity gap via
    dominant_motifs_per_part + evaluate() -- unchanged from existing report
    methodology, just fed motif_multiscale's sounding-note windows instead
    of make_beat_windows' onset-only ones. Threshold-method-independent
    (no clustering here), so computed once per piece, not swept."""
    windows = MM.make_sliding_windows(piece_dict, bar_beats, 1.0)
    if len(windows) < 2:
        return None
    embedded = MM.embed_windows_with_notes(model, piece_dict, windows, pad_beats=pad_beats)
    if len(embedded) < 2:
        return None

    snippet_by_tag = {tag: snippet for tag, snippet in windows}
    part_motifs = [U.dominant_motifs_per_part(snippet_by_tag[w["tag"]], note_to_motif) for w in embedded]
    emb = np.array([w["mean_emb"] for w in embedded])

    sim, intra, inter = U.evaluate(emb, part_motifs, windows, center=True)
    return {
        "n_windows": len(embedded),
        "intra_mean": float(np.mean(intra)) if intra else None,
        "inter_mean": float(np.mean(inter)) if inter else None,
        "gap": float(np.mean(intra) - np.mean(inter)) if intra and inter else None,
        "n_intra_pairs": len(intra),
        "n_inter_pairs": len(inter),
    }


# ---------------------------------------------------------------------------
# Metric 2: occurrence-level precision/recall/F1 against true_motif_runs
# ---------------------------------------------------------------------------

def label_occurrences_against_true_runs(occurrences, true_runs, min_overlap_frac=0.5):
    """Assigns each final occurrence the label of whichever true_motif_runs
    segment covers >= min_overlap_frac of the OCCURRENCE's own span (not the
    true run's -- an occurrence should be judged by how much of ITSELF lands
    inside a real motif, not diluted by a long true run it barely touches).
    -1 (unannotated/no adequate match) if nothing clears the bar."""
    labels = []
    for occ in occurrences:
        s0, e0 = occ["span"]
        occ_len = max(e0 - s0, 1e-9)
        best_frac, best_label = 0.0, -1
        for s, e, l in true_runs:
            ov = max(0.0, min(e0, e) - max(s0, s))
            frac = ov / occ_len
            if frac > best_frac:
                best_frac, best_label = frac, l
        labels.append(best_label if best_frac >= min_overlap_frac else -1)
    return labels


def occurrence_pairwise_prf(occurrences, true_runs, min_overlap_frac=0.5):
    """Same tp/fp/fn/tn -> precision/recall/F1 convention as
    urpattern_eval.pairwise_classification_metrics_multilabel, applied to
    pairs of final occurrences instead of pairs of raw windows: true_same =
    both occurrences matched to the same true_motif_runs label; pred_same =
    same cluster id."""
    labels = label_occurrences_against_true_runs(occurrences, true_runs, min_overlap_frac)
    labeled_idx = [i for i, l in enumerate(labels) if l != -1]

    tp = fp = fn = tn = 0
    for a in range(len(labeled_idx)):
        for b in range(a + 1, len(labeled_idx)):
            i, j = labeled_idx[a], labeled_idx[b]
            true_same = labels[i] == labels[j]
            pred_same = occurrences[i]["cluster"] == occurrences[j]["cluster"]
            if true_same and pred_same:
                tp += 1
            elif pred_same:
                fp += 1
            elif true_same:
                fn += 1
            else:
                tn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    recall = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 and not (np.isnan(precision) or np.isnan(recall)) else float("nan"))
    return {"precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "n_labeled": len(labeled_idx),
            "n_occurrences": len(occurrences)}


# ---------------------------------------------------------------------------
# Sweep driver
# ---------------------------------------------------------------------------

def run_sweep(model, pieces, out_dir, threshold_methods, percentiles, fixed_thresholds, min_cluster_size,
              pad_beats, min_overlap_frac):
    os.makedirs(out_dir, exist_ok=True)
    sweep_rows = []
    gap_rows = []

    for piece_name in pieces:
        print(f"=== {piece_name} ===", flush=True)
        piece_dict = U.load_piece(piece_name)
        piece_dict = U.drop_pickup_measure(piece_dict)
        note_to_motif = U.load_annotations(piece_name)
        true_runs = U.true_motif_runs(piece_dict, note_to_motif)
        bar_beats = MM.infer_bar_beats(piece_dict)

        print(f"  gap diagnostic (1bar, bar_beats={bar_beats})...", flush=True)
        gap = compute_intra_inter_gap(model, piece_dict, note_to_motif, bar_beats, pad_beats=pad_beats)
        gap_row = {"piece": piece_name, "bar_beats": bar_beats}
        gap_row.update(gap or {"n_windows": 0, "intra_mean": None, "inter_mean": None, "gap": None,
                                "n_intra_pairs": 0, "n_inter_pairs": 0})
        gap_rows.append(gap_row)
        print(f"    gap={gap_row.get('gap')}", flush=True)

        for method in threshold_methods:
            if method.startswith("percentile"):
                sweep_values = [("percentile", pct) for pct in percentiles]
            elif method == "fixed":
                sweep_values = [("fixed", fv) for fv in fixed_thresholds]
            else:
                sweep_values = [(None, None)]

            for value_kind, value in sweep_values:
                pct = value if value_kind == "percentile" else None
                fixed_val = value if value_kind == "fixed" else 0.1
                label = f"{method}" + (f"_p{pct:.0f}" if pct is not None else "") \
                    + (f"_t{fixed_val:.3f}" if value_kind == "fixed" else "")
                print(f"  [{label}] running cascade...", flush=True)
                stage_occurrences = MM.run_cascade(
                    model, piece_dict, pad_beats,
                    threshold_method=method,
                    threshold_percentile=pct if pct is not None else 95.0,
                    fixed_threshold=fixed_val,
                )
                aggregated = MM.aggregate_occurrences(stage_occurrences, min_recurrence=min_cluster_size)
                metrics = occurrence_pairwise_prf(aggregated, true_runs, min_overlap_frac=min_overlap_frac)

                row = {"piece": piece_name, "threshold_method": method, "percentile": pct,
                       "fixed_threshold": fixed_val if value_kind == "fixed" else None}
                row.update(metrics)
                # cascade_stage_defs now runs a single "multiwidth" stage (see its
                # docstring) instead of separate 1bar/2bar/1beat stages.
                for stage_name in ("multiwidth", "2bar"):
                    row[f"n_{stage_name}_raw"] = len(stage_occurrences.get(stage_name, []))
                sweep_rows.append(row)
                print(f"    n_occ={metrics['n_occurrences']} n_labeled={metrics['n_labeled']} "
                      f"P={metrics['precision']:.3f} R={metrics['recall']:.3f} F1={metrics['f1']:.3f}"
                      if metrics['n_labeled'] > 1 else
                      f"    n_occ={metrics['n_occurrences']} n_labeled={metrics['n_labeled']} (too few labeled pairs)",
                      flush=True)

    sweep_csv = os.path.join(out_dir, "threshold_sweep.csv")
    with open(sweep_csv, "w", newline="") as f:
        fieldnames = ["piece", "threshold_method", "percentile", "fixed_threshold", "precision", "recall", "f1",
                      "tp", "fp", "fn", "tn", "n_labeled", "n_occurrences",
                      "n_1bar_raw", "n_2bar_raw"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sweep_rows)
    print(f"Saved sweep -> {sweep_csv}")

    gap_csv = os.path.join(out_dir, "intra_inter_gap.csv")
    with open(gap_csv, "w", newline="") as f:
        fieldnames = ["piece", "bar_beats", "n_windows", "intra_mean", "inter_mean", "gap",
                      "n_intra_pairs", "n_inter_pairs"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(gap_rows)
    print(f"Saved gap diagnostic -> {gap_csv}")

    return sweep_rows, gap_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pieces", default=",".join(DEFAULT_PIECES),
                     help="comma-separated URPattern annotated piece names")
    ap.add_argument("--threshold-methods", default=",".join(MM.THRESHOLD_METHODS))
    ap.add_argument("--percentiles", default=",".join(str(p) for p in DEFAULT_PERCENTILES),
                     help="only used for percentile_* threshold methods")
    ap.add_argument("--fixed-thresholds", default=",".join(str(t) for t in DEFAULT_FIXED_THRESHOLDS),
                     help="only used for the 'fixed' threshold method -- swept like percentiles, "
                          "not a single value, to trace out a real precision/recall trade-off curve")
    ap.add_argument("--min-cluster-size", type=int, default=3)
    ap.add_argument("--pad-beats", type=float, default=4.0)
    ap.add_argument("--min-overlap-frac", type=float, default=0.5,
                     help="fraction of an occurrence's own span that must land inside a "
                          "true_motif_runs segment for it to be scored as that motif")
    ap.add_argument("--out-dir", default=_os.path.join(_P.HOME_ANALYSIS_OUT, "pattern_recognition/multiscale_sweep"))
    args = ap.parse_args()

    pieces = [p.strip() for p in args.pieces.split(",") if p.strip()]
    threshold_methods = [m.strip() for m in args.threshold_methods.split(",") if m.strip()]
    percentiles = [float(p) for p in args.percentiles.split(",") if p.strip()]
    fixed_thresholds = [float(t) for t in args.fixed_thresholds.split(",") if t.strip()]

    model = U.load_model(args.ckpt)
    run_sweep(model, pieces, args.out_dir, threshold_methods, percentiles, fixed_thresholds,
              args.min_cluster_size, args.pad_beats, args.min_overlap_frac)


if __name__ == "__main__":
    main()
