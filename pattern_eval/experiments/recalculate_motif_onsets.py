#!/usr/bin/env python3
"""Recalculate motif-start metrics from unified evaluation records, without inference."""
import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import evaluate_pattern_retrieval as E


def recalculate(source, cache):
    record = json.loads(source.read_text())
    args = SimpleNamespace(**record['args'])
    results = copy.deepcopy(record['piece_results'])
    for result in results:
        if result['status'] != 'ok':
            continue
        name = result['piece']
        if name not in cache:
            piece = E.PR.load_piece(name)
            cache[name] = E.PR._note_lookup(piece)
        lookup = cache[name]
        if 'occurrences' in result:
            occurrences = {int(k): [frozenset(o) for o in v] for k, v in result['occurrences'].items()}
            queries = {int(k): [frozenset(o) for o in v] for k, v in result['query_occurrences'].items()}
        else:
            occurrences = E.PR._occurrences_by_label(name, set(lookup))
            refs = E.PR.ref_occurrences_by_label(name, sorted(occurrences), occurrences, lookup, args.min_ref_match)
            if args.exclude_containing_motifs:
                occurrences, refs, _ = E.filter_containing_occurrences(occurrences, refs, lookup)
            queries = {}
            for label, occs in occurrences.items():
                if args.query_mode == 'ref':
                    queries[label] = [refs.get(label, occs[0])]
                elif args.query_mode == 'first':
                    queries[label] = occs[:1]
                elif args.query_mode == 'first-k':
                    queries[label] = occs[:args.query_k]
                else:
                    queries[label] = occs
        references = [occ for label, occs in occurrences.items() for occ in occs
                      if args.include_query or occ not in queries.get(label, [])]
        old = result['metrics']
        if len(references) != old['n_reference'] or sum(map(len, references)) != old['n_reference_notes']:
            raise ValueError(f'{name}: reconstructed annotations differ from saved reference counts')
        for row in result['rows']:
            if not set(row['midi_indices']) <= lookup.keys():
                raise ValueError(f'{name}: prediction contains unavailable note IDs')
            start = min(lookup[mid][0] for mid in row['midi_indices'])
            if abs(start - row['start_time']) > 1e-6:
                raise ValueError(f'{name}: reconstructed timing differs from saved prediction')
        onset = E.SOFT.motif_onset_metrics(result['rows'], occurrences, lookup, queries,
                                           exclude_query=not args.include_query)
        result['metrics'].update({k: v for k, v in onset.items() if k != 'rows'})
        for row, onset_row in zip(result['rows'], onset['rows']):
            row.update(onset_row)
        for label, metrics in result['per_label'].items():
            label = int(label)
            subset = [row for row in result['rows'] if row['rep_label'] == label]
            onset = E.SOFT.motif_onset_metrics(subset, {label: occurrences[label]}, lookup, queries,
                                               exclude_query=not args.include_query)
            metrics.update({k: v for k, v in onset.items() if k != 'rows'})
        result['onset_definition'] = 'motif_start_same_label_round6_one_to_one'
        result['occurrences'] = {label: [sorted(occ) for occ in occs] for label, occs in occurrences.items()}
        result['query_occurrences'] = {label: [sorted(occ) for occ in occs] for label, occs in queries.items()}
    out = source.parent / 'motif_onset'
    out.mkdir(exist_ok=True)
    args.output_dir = str(out)
    E.write_reports(out, args, results, extra={'recalculated_from': str(source.resolve()),
                                              'model_inference_rerun': False})
    summary = E.aggregate(results, args.candidate_pools[0])
    print(source.parent.name, {k: summary[k] for k in
          ('n_matched_onsets', 'n_reference_onsets', 'micro_onset_precision',
           'micro_onset_coverage', 'micro_onset_f1', 'macro_onset_coverage')}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('records', nargs='+', type=Path, help='Unified retrieval_metrics.json files')
    args = parser.parse_args()
    E.PR.load_runtime_dependencies()
    cache = {}
    for source in args.records:
        recalculate(source, cache)


if __name__ == '__main__':
    main()
