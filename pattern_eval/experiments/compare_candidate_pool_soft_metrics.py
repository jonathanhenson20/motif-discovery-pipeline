#!/usr/bin/env python3
"""Compare retrieval candidate pools with soft note/onset metrics."""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()

import argparse
import csv
import json
import os
import sys
from collections import defaultdict, Counter

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pattern_retrieval as PR  # noqa: E402
from qualifying_pieces import QUALIFYING_26  # noqa: E402
from similarity_kernels import (  # noqa: E402
    add_kernel_args,
    fit_note_transform,
    score as kernel_score,
    transform_note_embeddings,
    validate_kernel_args,
)


ORIGINAL_CHECKPOINT = (
    "/work/nvme/bfje/hyu56/RAModel/model_cache/patterngraph/"
    "original/original_config.ckpt"
)
ORIGINAL_CFG = (
    "/work/nvme/bfje/hyu56/RAModel/model_cache/patterngraph/"
    "original/config.yaml"
)


def _parse_pieces(value):
    if value == "qualifying26":
        return list(QUALIFYING_26)
    pieces = [part.strip() for part in value.split(",") if part.strip()]
    if not pieces:
        raise argparse.ArgumentTypeError("--pieces must be qualifying26 or a comma list")
    return pieces


def _kernel_args(args):
    return {
        "kernel": args.similarity_kernel,
        "poly_degree": args.kernel_poly_degree,
        "poly_scale": args.kernel_poly_scale,
        "poly_offset": args.kernel_poly_offset,
        "rbf_gamma": args.kernel_rbf_gamma,
        "eps": args.kernel_eps,
    }


def note_rows(piece):
    rows = []
    for measure in piece["measures"]:
        measure_start = float(measure["start"])
        for note in measure["notes"]:
            midi_idx = int(note["midi_idx"])
            start = measure_start + float(note["start"])
            dur = float(note.get("dur", 0.0))
            rows.append({
                "midi_idx": midi_idx,
                "part": int(note.get("part", 0)),
                "start": start,
                "end": start + dur,
            })
    rows.sort(key=lambda row: (row["start"], row["part"], row["midi_idx"]))
    return rows


def occurrence_duration(occ, lookup):
    starts = [lookup[idx][0] for idx in occ if idx in lookup]
    ends = [lookup[idx][2] for idx in occ if idx in lookup]
    if not starts or not ends:
        return 0.0
    return max(ends) - min(starts)


def old_candidate_rows(label, occurrences, ordered_midi, emb, candidate_stride):
    lengths = {len(occ) for occ in occurrences[label]}
    return list(PR.candidate_spans(ordered_midi, emb, lengths, candidate_stride))


def time_window_candidate_rows(notes, emb, row_of, durations, include_overlap=False, eps=1e-9):
    candidates = {}
    for duration in durations:
        if duration <= 0:
            continue
        for anchor in notes:
            start = anchor["start"]
            end = start + duration
            if include_overlap:
                idxs = frozenset(
                    note["midi_idx"] for note in notes
                    if note["start"] < end - eps and note["end"] > start + eps
                )
            else:
                idxs = frozenset(
                    note["midi_idx"] for note in notes
                    if start - eps <= note["start"] < end - eps
                )
            rows = [row_of[idx] for idx in idxs if idx in row_of]
            if not rows:
                continue
            if idxs not in candidates:
                candidates[idxs] = {
                    "start_row": min(rows),
                    "end_row": max(rows),
                    "midi_indices": idxs,
                    "embedding": emb[rows].mean(axis=0),
                }
    return list(candidates.values())


def retrieve_from_candidates(label, candidates, query_vec, query_occs, exclude_query, kernel_args):
    rows = []
    for cand in candidates:
        if exclude_query and any(cand["midi_indices"] == q for q in query_occs):
            continue
        score = kernel_score(PR.np, query_vec, cand["embedding"], **kernel_args)
        rows.append({
            "rep_label": label,
            "score": score,
            "target_score": score,
            "other_score": None,
            "start_row": cand["start_row"],
            "end_row": cand["end_row"],
            "midi_indices": cand["midi_indices"],
        })
    rows.sort(key=lambda row: -row["score"])
    return rows


def prototype_for_label(label, occurrences, row_of, emb, query_mode, ref_occurrences,
                        query_k=1):
    if query_mode == "first-k":
        query_occs = list(occurrences[label][:max(1, query_k)])
        rows = []
        for occ in query_occs:
            rows.extend(row_of[idx] for idx in occ if idx in row_of)
        if not rows:
            return None, []
        return emb[rows].mean(axis=0), query_occs
    return PR.prototype_for_label(label, occurrences, row_of, emb, query_mode, ref_occurrences)


def onset_set(indices, lookup, ndigits=6):
    """Internal note onsets, retained for legacy note-matching tie breaks."""
    return {
        round(float(lookup[idx][0]), ndigits)
        for idx in indices
        if idx in lookup
    }


def motif_onset_set(indices, lookup, ndigits=6):
    starts = [float(lookup[idx][0]) for idx in indices if idx in lookup]
    return {round(min(starts), ndigits)} if starts else set()


def motif_onset_metrics(plan, occurrences, lookup, query_occs_by_label=None,
                         exclude_query=True):
    """Match motif starts independently of note overlap, one-to-one by label/time."""
    queries = query_occs_by_label or {}
    available = Counter()
    for label, occs in occurrences.items():
        for occ in occs:
            if exclude_query and occ in queries.get(label, []):
                continue
            for start in motif_onset_set(occ, lookup):
                available[label, start] += 1
    n_reference = sum(available.values())
    rows = []
    n_predicted = n_matched = 0
    for row in plan:
        starts = motif_onset_set(row['midi_indices'], lookup)
        start = next(iter(starts), None)
        key = (row['rep_label'], start)
        matched = start is not None and available[key] > 0
        if matched:
            available[key] -= 1
        n_predicted += len(starts)
        n_matched += int(matched)
        rows.append(dict(motif_start=start, onset_match=matched,
                         onset_precision=float(matched), onset_recall=float(matched),
                         onset_f1=float(matched), best_onset_jaccard=float(matched)))
    precision, recall, f1 = _prf(n_matched, n_predicted, n_reference)
    return dict(onset_precision=precision, onset_coverage=recall, onset_f1=f1,
                mean_best_onset_jaccard=n_matched / len(plan) if plan else 0.,
                n_reference_onsets=n_reference, n_predicted_onsets=n_predicted,
                n_matched_onsets=n_matched, rows=rows)


def _prf(intersection, pred_total, ref_total):
    precision = intersection / pred_total if pred_total else 0.0
    recall = intersection / ref_total if ref_total else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def soft_retrieval_metrics(plan, occurrences, lookup, query_occs_by_label=None,
                           exclude_query=True):
    query_occs_by_label = query_occs_by_label or {}
    gt_by_label = defaultdict(list)
    all_gt = []
    for label, occs in occurrences.items():
        query_occs = query_occs_by_label.get(label, [])
        for occ in occs:
            if exclude_query and any(occ == q for q in query_occs):
                continue
            ref = {
                "label": label,
                "midi_indices": occ,
                "onsets": onset_set(occ, lookup),
            }
            gt_by_label[label].append(ref)
            all_gt.append(ref)

    matched_by_label = defaultdict(set)
    detailed = []
    note_inter_total = 0
    note_pred_total = 0
    onset_inter_total = 0
    onset_pred_total = 0
    exact_tp = 0

    for row in plan:
        label = row["rep_label"]
        pred = row["midi_indices"]
        pred_onsets = onset_set(pred, lookup)
        best_i = None
        best_tuple = (-1.0, -1.0, 0, 0, 0, 0)
        for i, ref in enumerate(gt_by_label.get(label, [])):
            if i in matched_by_label[label]:
                continue
            note_inter = len(pred & ref["midi_indices"])
            note_union = len(pred | ref["midi_indices"])
            onset_inter = len(pred_onsets & ref["onsets"])
            onset_union = len(pred_onsets | ref["onsets"])
            note_jacc = note_inter / note_union if note_union else 0.0
            onset_jacc = onset_inter / onset_union if onset_union else 0.0
            key = (note_jacc, onset_jacc, note_inter, onset_inter, -note_union, -onset_union)
            if key > best_tuple:
                best_tuple = key
                best_i = i

        if best_i is not None:
            matched_by_label[label].add(best_i)
            ref = gt_by_label[label][best_i]
            note_inter = len(pred & ref["midi_indices"])
            onset_inter = len(pred_onsets & ref["onsets"])
            note_ref = len(ref["midi_indices"])
            onset_ref = len(ref["onsets"])
            note_jacc = (
                note_inter / len(pred | ref["midi_indices"])
                if len(pred | ref["midi_indices"]) else 0.0
            )
            onset_jacc = (
                onset_inter / len(pred_onsets | ref["onsets"])
                if len(pred_onsets | ref["onsets"]) else 0.0
            )
            exact = pred == ref["midi_indices"]
        else:
            note_inter = 0
            onset_inter = 0
            note_ref = 0
            onset_ref = 0
            note_jacc = 0.0
            onset_jacc = 0.0
            exact = False

        note_pred = len(pred)
        onset_pred = len(pred_onsets)
        note_p, note_r, note_f1 = _prf(note_inter, note_pred, note_ref)
        onset_p, onset_r, onset_f1 = _prf(onset_inter, onset_pred, onset_ref)
        exact_tp += int(exact)
        note_inter_total += note_inter
        note_pred_total += note_pred
        onset_inter_total += onset_inter
        onset_pred_total += onset_pred
        detailed.append({
            **row,
            "exact_match": exact,
            "best_note_jaccard": note_jacc,
            "best_onset_jaccard": onset_jacc,
            "note_precision": note_p,
            "note_recall": note_r,
            "note_f1": note_f1,
            "onset_precision": onset_p,
            "onset_recall": onset_r,
            "onset_f1": onset_f1,
        })

    note_ref_total = sum(len(ref["midi_indices"]) for ref in all_gt)
    onset_ref_total = sum(len(ref["onsets"]) for ref in all_gt)
    note_p, note_r, note_f1 = _prf(note_inter_total, note_pred_total, note_ref_total)
    onset_p, onset_r, onset_f1 = _prf(onset_inter_total, onset_pred_total, onset_ref_total)
    exact_p, exact_r, exact_f1 = _prf(exact_tp, len(plan), len(all_gt))
    result = {
        "n_retrieved": len(plan),
        "n_reference": len(all_gt),
        "exact_tp": exact_tp,
        "exact_precision": exact_p,
        "exact_recall": exact_r,
        "exact_f1": exact_f1,
        "note_precision": note_p,
        "note_coverage": note_r,
        "note_f1": note_f1,
        "onset_precision": onset_p,
        "onset_coverage": onset_r,
        "onset_f1": onset_f1,
        "mean_best_note_jaccard": float(PR.np.mean([r["best_note_jaccard"] for r in detailed])) if detailed else 0.0,
        "mean_best_onset_jaccard": float(PR.np.mean([r["best_onset_jaccard"] for r in detailed])) if detailed else 0.0,
        "rows": detailed,
    }
    # Preserve note/exact matching, but score motif starts independently.
    onset = motif_onset_metrics(plan, occurrences, lookup, query_occs_by_label, exclude_query)
    result.update({k: v for k, v in onset.items() if k != 'rows'})
    for row, onset_row in zip(detailed, onset['rows']):
        row.update(onset_row)
    return result


def evaluate_piece(model, cfg_path, piece_name, args, kernel_args, candidate_pool):
    piece = PR.load_piece(piece_name)
    lookup = PR._note_lookup(piece)
    notes = note_rows(piece)
    concat, *_ = PR.concatenate_parts(piece)
    graph_kwargs = PR.graph_kwargs_from_cfg(cfg_path)
    if getattr(args, "horizontal_window_beats", None) is not None:
        graph_kwargs["horizontal_window_beats"] = args.horizontal_window_beats
    ordered_midi, emb = PR.encode_ordered_notes(
        model,
        concat,
        lookup,
        graph_kwargs=graph_kwargs,
        center=not args.no_center_embeddings,
    )
    note_transform = fit_note_transform(PR.np, emb, args.similarity_kernel, eps=args.kernel_eps)
    sim_emb = transform_note_embeddings(emb, note_transform)
    row_of = {idx: i for i, idx in enumerate(ordered_midi)}
    occurrences = PR._occurrences_by_label(piece_name, set(ordered_midi))
    labels = sorted(occurrences)
    ref_occurrences = PR.ref_occurrences_by_label(
        piece_name, labels, occurrences, lookup, min_match=args.min_ref_match)
    filter_report = None
    if getattr(args, "exclude_containing_motifs", False):
        from annotation_filter import filter_containing_occurrences
        occurrences, ref_occurrences, filter_report = filter_containing_occurrences(
            occurrences, ref_occurrences, lookup)
        labels = sorted(occurrences)

    query_by_label = {}
    query_occs_by_label = {}
    for label in labels:
        query, query_occs = prototype_for_label(
            label, occurrences, row_of, sim_emb, args.query_mode, ref_occurrences,
            query_k=getattr(args, "query_k", 1))
        if query is None:
            continue
        query_by_label[label] = query
        query_occs_by_label[label] = query_occs

    per_label = {}
    for label, query in query_by_label.items():
        if candidate_pool == "old":
            candidates = old_candidate_rows(
                label, occurrences, ordered_midi, sim_emb, args.candidate_stride)
        else:
            if args.duration_mode == "ref":
                durations = [
                    occurrence_duration(query_occs_by_label[label][0], lookup)
                ]
            else:
                durations = [
                    occurrence_duration(occ, lookup)
                    for occ in occurrences[label]
                ]
            durations = sorted({round(d, 9) for d in durations if d > 0})
            candidates = time_window_candidate_rows(
                notes, sim_emb, row_of, durations,
                include_overlap=args.include_overlap)
        per_label[label] = retrieve_from_candidates(
            label, candidates, query, query_occs_by_label[label],
            exclude_query=not args.include_query, kernel_args=kernel_args)

    if args.top_k == "auto":
        top_k = sum(
            len(occs) - (0 if args.include_query else len(query_occs_by_label.get(label, [])))
            for label, occs in occurrences.items()
        )
    elif args.top_k == "all":
        top_k = None
    else:
        top_k = int(args.top_k)

    plan = PR.build_overall_plan(per_label, top_k, avoid_overlap=not args.allow_overlap)
    metrics = soft_retrieval_metrics(
        plan, occurrences, lookup, query_occs_by_label,
        exclude_query=not args.include_query)
    return {
        "piece": piece_name,
        "candidate_pool": candidate_pool,
        "n_labels": len(labels),
        "top_k": top_k,
        "n_unresolved_ref": len([label for label in labels if label not in ref_occurrences]),
        "metrics": metrics,
        "annotation_filter": filter_report,
        "occurrences": occurrences,
        "query_occurrences": query_occs_by_label,
    }


def aggregate(rows):
    sums = defaultdict(float)
    n_ref = 0
    n_ret = 0
    for row in rows:
        m = row["metrics"]
        n_ref += m["n_reference"]
        n_ret += m["n_retrieved"]
        for key in ("exact_tp",):
            sums[key] += m[key]
        # Weighted by counts via reconstructing totals from precision/coverage.
        sums["note_inter"] += m["note_coverage"] * m["n_reference_notes"]
    return n_ref, n_ret, sums


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pieces", default="qualifying26", type=_parse_pieces)
    ap.add_argument("--checkpoint", default=ORIGINAL_CHECKPOINT)
    ap.add_argument("--cfg", default=ORIGINAL_CFG)
    ap.add_argument("--candidate-pools", default="old,time-window")
    ap.add_argument("--query-mode", choices=["ref", "first", "first-k", "all"], default="ref")
    ap.add_argument("--query-k", type=int, default=1,
                    help="Number of first occurrences to average when --query-mode first-k.")
    ap.add_argument("--candidate-stride", type=int, default=1)
    ap.add_argument("--top-k", default="auto")
    ap.add_argument("--min-ref-match", type=float, default=0.5)
    ap.add_argument("--include-query", action="store_true")
    ap.add_argument("--allow-overlap", action="store_true")
    ap.add_argument("--exclude-containing-motifs", action="store_true",
                    help="Remove strict note-set supersets across labels and same-label duplicates; retain partial overlaps.")
    ap.add_argument("--no-center-embeddings", action="store_true")
    ap.add_argument("--horizontal-window-beats", type=float, default=None)
    ap.add_argument("--duration-mode", choices=["ref", "all-occurrences"], default="ref")
    ap.add_argument("--include-overlap", action="store_true")
    ap.add_argument("--output_dir", default="results/retrieval/soft_candidate_metrics")
    add_kernel_args(ap)
    args = ap.parse_args()

    candidate_pools = [p.strip() for p in args.candidate_pools.split(",") if p.strip()]
    unknown = [p for p in candidate_pools if p not in {"old", "time-window"}]
    if unknown:
        ap.error(f"unknown candidate pool(s): {unknown}")
    if args.candidate_stride < 1:
        ap.error("--candidate-stride must be >= 1")
    if args.query_k < 1:
        ap.error("--query-k must be >= 1")
    if args.top_k not in ("auto", "all"):
        try:
            if int(args.top_k) < 1:
                raise ValueError
        except ValueError:
            ap.error("--top-k must be 'auto', 'all', or a positive integer")
    validate_kernel_args(ap, args)

    PR.load_runtime_dependencies()
    os.makedirs(args.output_dir, exist_ok=True)
    kernel_args = _kernel_args(args)
    model = PR.load_model(args.checkpoint, args.cfg)

    rows = []
    detail_rows = []
    filter_reports = {}
    for piece_name in args.pieces:
        print(f"  {piece_name}", flush=True)
        for pool in candidate_pools:
            result = evaluate_piece(model, args.cfg, piece_name, args, kernel_args, pool)
            metrics = result["metrics"]
            if result["annotation_filter"] is not None:
                filter_reports[piece_name] = result["annotation_filter"]
                report = result["annotation_filter"]
                print(f"    annotations: {report['n_before']} -> {report['n_after']}; "
                      f"REF replacements={len(report['ref_replacements'])}", flush=True)
            row = {
                "piece": piece_name,
                "candidate_pool": pool,
                "n_labels": result["n_labels"],
                "top_k": result["top_k"] if result["top_k"] is not None else "all",
                "n_unresolved_ref": result["n_unresolved_ref"],
                **{k: v for k, v in metrics.items() if k != "rows"},
            }
            rows.append(row)
            for rank, drow in enumerate(metrics["rows"], start=1):
                detail_rows.append({
                    "piece": piece_name,
                    "candidate_pool": pool,
                    "rank": rank,
                    "rep_label": drow["rep_label"],
                    "score": drow["score"],
                    "n_notes": len(drow["midi_indices"]),
                    "exact_match": drow["exact_match"],
                    "best_note_jaccard": drow["best_note_jaccard"],
                    "best_onset_jaccard": drow["best_onset_jaccard"],
                    "note_precision": drow["note_precision"],
                    "note_recall": drow["note_recall"],
                    "onset_precision": drow["onset_precision"],
                    "onset_recall": drow["onset_recall"],
                })
            print(
                f"    {pool}: exact_F1={metrics['exact_f1']:.4f} "
                f"note_cov={metrics['note_coverage']:.4f} "
                f"onset_cov={metrics['onset_coverage']:.4f}",
                flush=True,
            )

    aggregate_rows = []
    for pool in candidate_pools:
        subset = [row for row in rows if row["candidate_pool"] == pool]
        exact_tp = sum(row["exact_tp"] for row in subset)
        n_ret = sum(row["n_retrieved"] for row in subset)
        n_ref = sum(row["n_reference"] for row in subset)
        # Rebuild global note/onset totals from per-row precision denominators.
        note_inter = 0.0
        note_pred = 0.0
        note_ref = 0.0
        onset_inter = 0.0
        onset_pred = 0.0
        onset_ref = 0.0
        for drow in [r for r in detail_rows if r["candidate_pool"] == pool]:
            pred_notes = drow["n_notes"]
            inter = drow["note_precision"] * pred_notes
            note_inter += inter
            note_pred += pred_notes
            if drow["note_recall"] > 0:
                note_ref += inter / drow["note_recall"]
            pred_onsets = pred_notes
            onset_inter_i = drow["onset_precision"] * pred_onsets
            onset_inter += onset_inter_i
            onset_pred += pred_onsets
            if drow["onset_recall"] > 0:
                onset_ref += onset_inter_i / drow["onset_recall"]
        # Use piece-level reference totals for coverage denominators; detail rows
        # omit unmatched references, so fall back to averaged reported coverage.
        exact_p, exact_r, exact_f1 = _prf(exact_tp, n_ret, n_ref)
        aggregate_rows.append({
            "candidate_pool": pool,
            "n_pieces": len(subset),
            "n_retrieved": n_ret,
            "n_reference": n_ref,
            "exact_tp": exact_tp,
            "exact_precision": exact_p,
            "exact_recall": exact_r,
            "exact_f1": exact_f1,
            "macro_note_coverage": float(PR.np.mean([r["note_coverage"] for r in subset])),
            "macro_note_f1": float(PR.np.mean([r["note_f1"] for r in subset])),
            "macro_onset_coverage": float(PR.np.mean([r["onset_coverage"] for r in subset])),
            "macro_onset_f1": float(PR.np.mean([r["onset_f1"] for r in subset])),
            "macro_best_note_jaccard": float(PR.np.mean([r["mean_best_note_jaccard"] for r in subset])),
            "macro_best_onset_jaccard": float(PR.np.mean([r["mean_best_onset_jaccard"] for r in subset])),
        })

    piece_csv = os.path.join(args.output_dir, "piece_soft_metrics.csv")
    detail_csv = os.path.join(args.output_dir, "retrieved_soft_metrics.csv")
    summary_csv = os.path.join(args.output_dir, "summary_soft_metrics.csv")
    json_path = os.path.join(args.output_dir, "soft_metrics.json")

    with open(piece_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(detail_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(detail_rows[0]) if detail_rows else ["piece", "candidate_pool", "rank"])
        writer.writeheader()
        writer.writerows(detail_rows)
    with open(summary_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(aggregate_rows[0]))
        writer.writeheader()
        writer.writerows(aggregate_rows)
    with open(json_path, "w") as f:
        json.dump({
            "args": vars(args),
            "annotation_filters": filter_reports,
            "summary": aggregate_rows,
            "piece_results": rows,
        }, f, indent=2)

    print("\nAggregate soft metrics:")
    for row in aggregate_rows:
        print(
            f"  {row['candidate_pool']}: exact_F1={row['exact_f1']:.4f} "
            f"macro_note_cov={row['macro_note_coverage']:.4f} "
            f"macro_onset_cov={row['macro_onset_coverage']:.4f}",
            flush=True,
        )
    print(f"wrote {piece_csv}")
    print(f"wrote {detail_csv}")
    print(f"wrote {summary_csv}")
    print(f"wrote {json_path}")


if __name__ == "__main__":
    main()
