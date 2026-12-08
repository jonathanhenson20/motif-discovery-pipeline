"""Filter out redundant annotated occurrences before retrieval scoring.

Reconstructed from its three call sites (evaluate_pattern_retrieval.py,
compare_candidate_pool_soft_metrics.py, recalculate_motif_onsets.py) and the
--exclude-containing-motifs CLI help text ("Remove strict note-set supersets
across labels and same-label duplicates; retain partial overlaps"), after
this module went missing from the hyu_boundary push. Replace with Huiran's
original if/when it resurfaces.
"""

from collections import defaultdict


def filter_containing_occurrences(occurrences, ref_occurrences, lookup):
    """Drop occurrences that are redundant with a smaller one.

    Two kinds of redundancy are removed, across the whole piece (not just
    within a label):
      - strict supersets: an occurrence whose note set properly contains
        another occurrence's note set (a bigger annotation that just
        subsumes a smaller, more specific one).
      - same-label duplicates: two occurrences of the SAME label with an
        identical note set.
    Occurrences that only partially overlap (neither a subset nor a superset
    of another) are left untouched.

    Args:
        occurrences: {label: [frozenset(midi_idx), ...]}.
        ref_occurrences: {label: frozenset(midi_idx)} REF occurrence per label.
        lookup: {midi_idx: (onset, pitch, end)} -- not needed for the set-only
            containment rule, kept for interface parity with callers.

    Returns:
        (filtered_occurrences, filtered_ref_occurrences, report)
    """
    flat = []  # (label, occ), same-label duplicates already collapsed
    n_before = 0
    n_removed_duplicates = 0
    for label, occs in occurrences.items():
        seen = set()
        for occ in occs:
            n_before += 1
            if occ in seen:
                n_removed_duplicates += 1
                continue
            seen.add(occ)
            flat.append((label, occ))

    occ_sets = [occ for _, occ in flat]
    kept = []
    removed_supersets = []
    for i, (label, occ) in enumerate(flat):
        if any(j != i and other < occ for j, other in enumerate(occ_sets)):
            removed_supersets.append((label, occ))
        else:
            kept.append((label, occ))

    filtered = defaultdict(list)
    for label, occ in kept:
        filtered[label].append(occ)
    filtered_occurrences = dict(filtered)

    filtered_ref_occurrences = {
        label: ref for label, ref in ref_occurrences.items()
        if label in filtered_occurrences and ref in filtered_occurrences[label]
    }

    report = {
        "n_occurrences_before": n_before,
        "n_occurrences_after": sum(len(v) for v in filtered_occurrences.values()),
        "n_removed_duplicates": n_removed_duplicates,
        "n_removed_supersets": len(removed_supersets),
        "n_labels_before": len(occurrences),
        "n_labels_after": len(filtered_occurrences),
        "n_refs_dropped": len(ref_occurrences) - len(filtered_ref_occurrences),
        "removed_supersets": [
            {"label": label, "midi_indices": sorted(occ)} for label, occ in removed_supersets
        ],
    }
    return filtered_occurrences, filtered_ref_occurrences, report
