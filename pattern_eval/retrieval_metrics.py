"""Retrieval-plan precision/recall/F1 utilities."""

from collections import defaultdict


def span_jaccard(a, b):
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / len(a | b)


def retrieval_plan_metrics(plan, occurrences, query_occs_by_label=None,
                           overlap_threshold=0.5, exclude_query=True):
    """Score a labeled retrieval plan against annotated occurrences.

    Args:
        plan: list of rows with `rep_label` and `midi_indices`.
        occurrences: {label: [frozenset(midi_idx), ...]} reference occurrences.
        query_occs_by_label: {label: [frozenset(...), ...]} query/REF occurrences.
        overlap_threshold: minimum note-set Jaccard for a retrieved span to
            match a reference occurrence.
        exclude_query: when true, query/REF occurrences are removed from the
            reference set before scoring.

    Returns:
        dict with overall precision/recall/F1, per_label metrics, and rows
        annotated with TP/FP and best_jaccard.
    """
    query_occs_by_label = query_occs_by_label or {}
    gt = []
    gt_by_label = defaultdict(list)
    for label, occs in occurrences.items():
        query_occs = query_occs_by_label.get(label, [])
        for occ in occs:
            if exclude_query and any(occ == q for q in query_occs):
                continue
            idx = len(gt)
            gt.append((label, occ))
            gt_by_label[label].append(idx)

    matched_gt = set()
    detailed = []
    for row in plan:
        label = row["rep_label"]
        best_i, best_j = None, 0.0
        for i in gt_by_label.get(label, []):
            if i in matched_gt:
                continue
            jacc = span_jaccard(row["midi_indices"], gt[i][1])
            if jacc > best_j:
                best_i, best_j = i, jacc
        is_tp = best_i is not None and best_j >= overlap_threshold
        if is_tp:
            matched_gt.add(best_i)
        detailed.append({**row, "is_tp": is_tp, "best_jaccard": best_j})

    def _counts(rows, ref_indices):
        tp = sum(1 for row in rows if row["is_tp"])
        fp = len(rows) - tp
        matched = {
            i for i in ref_indices
            if any(row["is_tp"] and row["rep_label"] == gt[i][0]
                   and span_jaccard(row["midi_indices"], gt[i][1]) >= overlap_threshold
                   for row in rows)
        }
        fn = len(ref_indices) - len(matched)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "n_reference": len(ref_indices),
        }

    overall = _counts(detailed, list(range(len(gt))))
    per_label = {}
    for label in sorted(occurrences):
        rows = [row for row in detailed if row["rep_label"] == label]
        per_label[label] = _counts(rows, gt_by_label.get(label, []))

    return {**overall, "per_label": per_label, "rows": detailed}
