#!/usr/bin/env python3
"""Unified thresholded, exact, note-coverage and onset-coverage evaluation."""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pattern_retrieval as PR
import compare_pattern_retrieval as HARD
import compare_candidate_pool_soft_metrics as SOFT
from annotation_filter import filter_containing_occurrences
from edge_policy import set_unconditioned_topk_edges
from similarity_kernels import add_kernel_args, validate_kernel_args, fit_note_transform, transform_note_embeddings

POOLS = ('part-time-window', 'old', 'time-window')


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pieces', type=HARD._parse_pieces, default='qualifying26')
    ap.add_argument('--checkpoint', default=PR.DEFAULT_CHECKPOINT)
    ap.add_argument('--cfg', default=PR.DEFAULT_CFG)
    ap.add_argument('--candidate-pools', default='part-time-window',
                    help='Comma list: part-time-window (default), old, time-window (all parts).')
    ap.add_argument('--query-mode', choices=['ref', 'first', 'first-k', 'all'], default='ref')
    ap.add_argument('--query-k', type=int, default=1)
    ap.add_argument('--candidate-stride', type=int, default=1,
                    help='Every N distinct onsets per part for time windows; N notes for old.')
    ap.add_argument('--top-k', default='auto')
    ap.add_argument('--overlap-threshold', type=float, default=.5)
    ap.add_argument('--min-ref-match', type=float, default=.5)
    inclusion = ap.add_mutually_exclusive_group()
    inclusion.add_argument('--include-query', dest='include_query', action='store_true')
    inclusion.add_argument('--exclude-query', dest='include_query', action='store_false')
    ap.set_defaults(include_query=True)
    ap.add_argument('--allow-overlap', action='store_true', help='Allow selected candidates to share notes.')
    ap.add_argument('--include-overlap', action='store_true', help='Include notes sounding across time-window boundaries.')
    ap.add_argument('--duration-mode', choices=['ref', 'all-occurrences'], default='ref')
    ap.add_argument('--exclude-containing-motifs', action='store_true')
    ap.add_argument('--edge-top-k', type=int)
    ap.add_argument('--horizontal-window-beats', type=float)
    ap.add_argument('--no-center-embeddings', action='store_true')
    ap.add_argument('--isolated', action='store_true',
                    help="2026-10-18: 'single pattern retrieval' -- retrieve each true pattern "
                         "independently, with its OWN top-k budget (per-label 'auto' = that "
                         "label's own reference-occurrence count, not the whole piece's) and NO "
                         "cross-pattern overlap avoidance, instead of merging every pattern in the "
                         "piece into one shared-budget plan (the default). The existing per-label "
                         "metrics already in this script slice rows back out of that SHARED plan "
                         "after the fact, so a pattern can still lose a candidate to a DIFFERENT "
                         "pattern competing for the same budget/overlap space -- --isolated removes "
                         "that cross-pattern interference entirely, scoring what each pattern could "
                         "retrieve entirely on its own.")
    ap.add_argument('--no-viz', action='store_true')
    ap.add_argument('--output_dir', '--output-dir', default='results/retrieval/unified')
    add_kernel_args(ap)
    args = ap.parse_args(argv)
    args.candidate_pools = list(dict.fromkeys(p.strip() for p in args.candidate_pools.split(',') if p.strip()))
    if not args.candidate_pools or any(p not in POOLS for p in args.candidate_pools):
        ap.error(f'--candidate-pools must contain one or more of {POOLS}')
    for key in ('candidate_stride', 'query_k', 'edge_top_k', 'horizontal_window_beats'):
        value = getattr(args, key)
        if value is not None and not value > 0:
            ap.error(f'--{key.replace("_", "-")} must be positive')
    if args.top_k not in ('auto', 'all'):
        try:
            if int(args.top_k) < 1:
                raise ValueError
        except ValueError:
            ap.error('--top-k must be auto, all, or a positive integer')
    if not 0 < args.overlap_threshold <= 1:
        ap.error('--overlap-threshold must be in (0, 1]')
    if not 0 <= args.min_ref_match <= 1:
        ap.error('--min-ref-match must be in [0, 1]')
    validate_kernel_args(ap, args)
    return args


def candidate_rows(pool, piece, label, occurrences, refs, lookup, ordered, emb, args):
    if pool == 'old':
        return SOFT.old_candidate_rows(label, occurrences, ordered, emb, args.candidate_stride)
    if args.duration_mode == 'ref':
        durations = [PR.reference_duration(label, occurrences, refs, lookup)]
    else:
        durations = sorted({SOFT.occurrence_duration(occ, lookup) for occ in occurrences[label]})
    if pool == 'time-window':
        # The legacy pool spans all parts; use the same temporal boundary rules.
        piece = {**piece, 'measures': [
            {**m, 'notes': [{**n, 'part': 0} for n in m['notes']]}
            for m in piece['measures']]}
    candidates = {}
    for duration in durations:
        if duration <= 0:
            continue
        for row in PR.part_time_candidates(piece, ordered, emb, duration,
                                           args.candidate_stride, args.include_overlap):
            candidates.setdefault(row['midi_indices'], row)
    return list(candidates.values())


def combined_metrics(plan, occurrences, lookup, queries, args):
    hard = HARD.retrieval_plan_metrics(plan, occurrences, queries, args.overlap_threshold,
                                      exclude_query=not args.include_query)
    soft = SOFT.soft_retrieval_metrics(plan, occurrences, lookup, queries,
                                       exclude_query=not args.include_query)
    metrics = {k: v for k, v in hard.items() if k not in ('rows', 'per_label')}
    metrics.update({k: v for k, v in soft.items() if k != 'rows'})
    # Keep exact denominators, including missed references and simultaneous onsets.
    references = [occ for label, occs in occurrences.items() for occ in occs
                  if args.include_query or occ not in queries.get(label, [])]
    metrics.update(
        n_reference_notes=sum(map(len, references)),
        n_reference_onsets=soft['n_reference_onsets'],
        n_predicted_notes=sum(len(row['midi_indices']) for row in plan),
        n_predicted_onsets=soft['n_predicted_onsets'],
        n_matched_notes=sum(round(row['note_precision'] * len(row['midi_indices'])) for row in soft['rows']),
        n_matched_onsets=soft['n_matched_onsets'])
    rows = [{**s, 'is_tp': h['is_tp'], 'best_jaccard': h['best_jaccard']}
            for h, s in zip(hard['rows'], soft['rows'])]
    return metrics, rows


def evaluate_piece(model, name, args):
    piece = PR.load_piece(name)
    lookup = PR._note_lookup(piece)
    concat, *_ = PR.concatenate_parts(piece)
    graph_kwargs = PR.graph_kwargs_from_cfg(args.cfg)
    if args.horizontal_window_beats is not None:
        graph_kwargs['horizontal_window_beats'] = args.horizontal_window_beats
    ordered, emb = PR.encode_ordered_notes(model, concat, lookup, graph_kwargs,
                                           center=not args.no_center_embeddings)
    emb = transform_note_embeddings(emb, fit_note_transform(PR.np, emb, args.similarity_kernel, eps=args.kernel_eps))
    row_of = {mid: i for i, mid in enumerate(ordered)}
    occurrences = PR._occurrences_by_label(name, set(ordered))
    refs = PR.ref_occurrences_by_label(name, sorted(occurrences), occurrences, lookup, args.min_ref_match)
    report = None
    if args.exclude_containing_motifs:
        occurrences, refs, report = filter_containing_occurrences(occurrences, refs, lookup)
    queries, vectors = {}, {}
    for label in sorted(occurrences):
        vectors[label], queries[label] = SOFT.prototype_for_label(
            label, occurrences, row_of, emb, args.query_mode, refs, args.query_k)
    top_k = (sum(len(occs) - (0 if args.include_query else len(queries[label]))
                 for label, occs in occurrences.items()) if args.top_k == 'auto'
             else None if args.top_k == 'all' else int(args.top_k))
    results = []
    for pool in args.candidate_pools:
        ranked = {}
        for label, query in vectors.items():
            if query is None:
                continue
            candidates = candidate_rows(pool, piece, label, occurrences, refs, lookup, ordered, emb, args)
            ranked[label] = SOFT.retrieve_from_candidates(label, candidates, query, queries[label],
                                                          not args.include_query, HARD._kernel_args(args))
        if args.isolated:
            # Single pattern retrieval: each label gets its OWN top-k budget
            # and plan, built and overlap-resolved independently -- then
            # concatenated. No label's candidates ever compete with another
            # label's for a shared slot (contrast with the default below,
            # where build_overall_plan pools every label into one ranked
            # list up front).
            plan = []
            for label, label_ranked in ranked.items():
                if args.top_k == 'auto':
                    label_top_k = len(occurrences[label]) - (0 if args.include_query else len(queries[label]))
                elif args.top_k == 'all':
                    label_top_k = None
                else:
                    label_top_k = int(args.top_k)
                if label_top_k != 0:
                    plan.extend(PR.build_overall_plan({label: label_ranked}, label_top_k, not args.allow_overlap))
        else:
            plan = [] if top_k == 0 else PR.build_overall_plan(ranked, top_k, not args.allow_overlap)
        metrics, details = combined_metrics(plan, occurrences, lookup, queries, args)
        per_label = {label: combined_metrics([r for r in plan if r['rep_label'] == label],
                                             {label: occurrences[label]}, lookup, queries, args)[0]
                     for label in sorted(occurrences)}
        serialized = []
        for rank, row in enumerate(details, 1):
            serialized.append({**row, **PR._row_with_time(row, lookup), 'rank': rank,
                               'parts': sorted({n.get('part', 0) for m in piece['measures']
                                                for n in m['notes'] if n['midi_idx'] in row['midi_indices']})})
        result = dict(piece=name, candidate_pool=pool, status='ok', n_labels=len(occurrences),
                      top_k='all' if top_k is None else top_k, metrics=metrics, per_label=per_label,
                      n_unresolved_ref=sum(label not in refs for label in occurrences),
                      unresolved_ref_labels=[label for label in occurrences if label not in refs],
                      graph_kwargs=graph_kwargs, annotation_filter=report, rows=serialized,
                      onset_definition='motif_start_same_label_round6_one_to_one',
                      occurrences={label: [sorted(occ) for occ in occs] for label, occs in occurrences.items()},
                      query_occurrences={label: [sorted(occ) for occ in occs] for label, occs in queries.items()},
                      ref_durations={label: PR.reference_duration(label, occurrences, refs, lookup)
                                     for label in occurrences})
        if not args.no_viz:
            PR.plot_retrieval_plan(str(Path(args.output_dir) / f'{name}_{pool}.png'), name,
                                   occurrences, queries, details, lookup, piece,
                                   exclude_query=not args.include_query)
        results.append(result)
    return results


def aggregate(results, pool):
    selected = [r for r in results if r['candidate_pool'] == pool]
    good = [r['metrics'] for r in selected if r['status'] == 'ok']
    out = dict(candidate_pool=pool, n_pieces_ok=len(good), n_pieces_failed=len(selected)-len(good))
    counts = ('tp', 'fp', 'fn', 'exact_tp', 'n_retrieved', 'n_reference',
              'n_reference_notes', 'n_reference_onsets', 'n_predicted_notes',
              'n_predicted_onsets', 'n_matched_notes', 'n_matched_onsets')
    out.update({key: sum(m[key] for m in good) for key in counts})
    for prefix, matched, predicted, reference in [
        ('micro_', out['tp'], out['tp']+out['fp'], out['tp']+out['fn']),
        ('exact_', out['exact_tp'], out['n_retrieved'], out['n_reference']),
        ('micro_note_', out['n_matched_notes'], out['n_predicted_notes'], out['n_reference_notes']),
        ('micro_onset_', out['n_matched_onsets'], out['n_predicted_onsets'], out['n_reference_onsets'])]:
        p, r, f = SOFT._prf(matched, predicted, reference)
        out.update({prefix+'precision': p, prefix+'recall': r, prefix+'f1': f})
    out['micro_note_coverage'] = out['micro_note_recall']
    out['micro_onset_coverage'] = out['micro_onset_recall']
    for key in ('precision', 'recall', 'f1', 'exact_precision', 'exact_recall', 'exact_f1',
                'note_precision', 'note_coverage', 'note_f1', 'onset_precision', 'onset_coverage',
                'onset_f1', 'mean_best_note_jaccard', 'mean_best_onset_jaccard'):
        out['macro_'+key.removeprefix('mean_')] = mean(m[key] for m in good) if good else None
    return out


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row)) or ['piece', 'status']
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()}
                         for row in rows)


def write_reports(out, args, results, extra=None):
    summary = [aggregate(results, pool) for pool in args.candidate_pools]
    write_csv(out/'summary.csv', summary)
    write_csv(out/'piece_retrieval_metrics.csv', [
        {k: v for k, v in r.items() if k not in ('metrics', 'per_label', 'rows', 'graph_kwargs', 'annotation_filter',
                                                 'occurrences', 'query_occurrences')}
        | r.get('metrics', {}) for r in results])
    write_csv(out/'label_retrieval_metrics.csv', [
        dict(piece=r['piece'], candidate_pool=r['candidate_pool'], label=label, **metrics)
        for r in results for label, metrics in r.get('per_label', {}).items()])
    write_csv(out/'retrieved_metrics.csv', [dict(piece=r['piece'], candidate_pool=r['candidate_pool'], **row)
                                          for r in results for row in r.get('rows', [])])
    payload = dict(args=vars(args), summary=summary, piece_results=results,
                   onset_definition='motif_start_same_label_round6_one_to_one')
    payload.update(extra or {})
    (out/'retrieval_metrics.json').write_text(json.dumps(payload, indent=2))


def _ensure_note_lookup_has_end(piece_dict, _orig=None):
    """PR._note_lookup / reference_duration() need (onset, pitch, end), but
    some bundles' urpattern_eval.py still returns 2-tuples (kept that way
    on purpose there, since several older scripts -- baseline_moemb.py,
    diagonal_extract.py, local_alignment.py, encoding_context_compare.py,
    urpattern_eval.py's own true/discovered_patterns_for_mir_eval -- build
    mir_eval.pattern tuples straight from it, and mir_eval hard-rejects
    anything but a strict 2-tuple). Wrap it here instead of editing the
    shared module, so this unified eval works either way without touching
    other scripts' behavior.
    """
    lookup = _orig(piece_dict) if _orig else None
    if lookup and len(next(iter(lookup.values()))) >= 3:
        return lookup
    out = {}
    for m in piece_dict["measures"]:
        m_start = float(m["start"])
        for n in m["notes"]:
            start = m_start + float(n["start"])
            out[n["midi_idx"]] = (start, float(n["pitch"]), start + float(n["dur"]))
    return out


def patch_note_lookup():
    """Apply the _ensure_note_lookup_has_end wrapper to PR._note_lookup.
    Call this once after PR.load_runtime_dependencies() -- main() does this
    itself, but any other script that calls PR functions directly (bypassing
    main(), e.g. to loop over custom piece variants) must call this too, or
    reference_duration()/part_time_candidates() will hit the same 2-tuple
    IndexError this was written to fix. Idempotent -- safe to call more than
    once (re-wraps the already-wrapped function harmlessly).
    """
    orig = PR._note_lookup
    PR._note_lookup = lambda piece_dict: _ensure_note_lookup_has_end(piece_dict, orig)


def main(argv=None):
    args = parse_args(argv)
    PR.load_runtime_dependencies()
    patch_note_lookup()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = PR.load_model(args.checkpoint, args.cfg)
    if args.edge_top_k is not None:
        set_unconditioned_topk_edges(model, args.edge_top_k)
    results = []
    for name in args.pieces:
        print(name, flush=True)
        try:
            piece_results = evaluate_piece(model, name, args)
        except Exception as exc:
            piece_results = [dict(piece=name, candidate_pool=pool, status='error', error=repr(exc))
                             for pool in args.candidate_pools]
            print(f'  ERROR: {exc!r}', flush=True)
        results.extend(piece_results)
        for result in piece_results:
            if result['status'] == 'ok':
                m = result['metrics']
                print(f"  {result['candidate_pool']}: F1={m['f1']:.4f} exact_F1={m['exact_f1']:.4f} "
                      f"note_cov={m['note_coverage']:.4f} onset_cov={m['onset_coverage']:.4f}", flush=True)
    write_reports(out, args, results)
    print(f'Results: {out}', flush=True)
    if not any(r['status'] == 'ok' for r in results):
        raise SystemExit('No pieces evaluated successfully; see retrieval_metrics.json')


if __name__ == '__main__':
    main()
