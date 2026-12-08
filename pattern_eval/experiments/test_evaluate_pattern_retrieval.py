import unittest
from contextlib import redirect_stderr
from io import StringIO
import numpy as np
import evaluate_pattern_retrieval as E


class UnifiedRetrievalTest(unittest.TestCase):
    def setUp(self):
        E.PR.np = np
        self.lookup = {0: (0., 60, 1.), 1: (0., 64, 1.), 2: (2., 65, 3.)}
        self.occs = {0: [frozenset({0, 1}), frozenset({2})]}
        self.plan = [{'rep_label': 0, 'midi_indices': frozenset({0, 1}), 'score': 1.}]

    def test_defaults_and_union_of_options(self):
        args = E.parse_args([])
        self.assertTrue(args.include_query)
        self.assertEqual(args.candidate_pools, ['part-time-window'])
        args = E.parse_args(['--exclude-query', '--candidate-pools', 'old,time-window,part-time-window',
                             '--query-mode', 'first-k', '--query-k', '2', '--duration-mode', 'all-occurrences',
                             '--include-overlap', '--allow-overlap', '--edge-top-k', '3',
                             '--horizontal-window-beats', '2', '--exclude-containing-motifs',
                             '--no-center-embeddings', '--similarity-kernel', 'rbf', '--kernel-rbf-gamma', '.1'])
        self.assertFalse(args.include_query)
        self.assertEqual(len(args.candidate_pools), 3)

    def test_invalid_options(self):
        for flags in [['--top-k', '0'], ['--query-k', '0'], ['--candidate-pools', ''],
                      ['--overlap-threshold', '2'], ['--candidate-stride', '0']]:
            with self.subTest(flags=flags), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                E.parse_args(flags)

    def test_metrics_and_chord_denominators(self):
        args = E.parse_args([])
        metrics, rows = E.combined_metrics(self.plan, self.occs, self.lookup, {}, args)
        self.assertEqual((metrics['tp'], metrics['fp'], metrics['fn']), (1, 0, 1))
        self.assertEqual(metrics['exact_tp'], 1)
        self.assertAlmostEqual(metrics['note_coverage'], 2/3)
        self.assertEqual(metrics['onset_coverage'], .5)
        self.assertEqual(metrics['n_predicted_onsets'], 1)
        summary = E.aggregate([{'candidate_pool': 'part-time-window', 'status': 'ok', 'metrics': metrics}],
                              'part-time-window')
        self.assertAlmostEqual(summary['micro_note_coverage'], 2/3)
        self.assertEqual(summary['micro_onset_coverage'], .5)
        self.assertTrue(rows[0]['is_tp'])
        self.assertTrue(rows[0]['exact_match'])

    def test_empty_plan_and_excluded_queries(self):
        args = E.parse_args(['--exclude-query'])
        metrics, rows = E.combined_metrics([], self.occs, self.lookup, self.occs, args)
        self.assertEqual(metrics['n_reference'], 0)
        self.assertEqual(metrics['n_reference_notes'], 0)
        self.assertEqual(metrics['f1'], 0)
        self.assertEqual(rows, [])

    def test_onset_is_motif_start_not_internal_notes(self):
        lookup = {0: (0, 60, 1), 1: (1, 62, 2), 2: (2, 64, 3),
                  3: (0, 80, .5), 4: (3, 81, 4)}
        occs = {0: [frozenset({0, 1, 2})]}
        # Wrong beginning, despite recovering two internal note onsets.
        wrong_start = [{'rep_label': 0, 'midi_indices': {1, 2}}]
        self.assertEqual(E.SOFT.motif_onset_metrics(wrong_start, occs, lookup)['onset_coverage'], 0)
        # Correct beginning, even with entirely different pitches and duration.
        right_start = [{'rep_label': 0, 'midi_indices': {3, 4}}]
        result = E.SOFT.motif_onset_metrics(right_start, occs, lookup)
        self.assertEqual(result['onset_coverage'], 1)
        self.assertEqual(result['n_reference_onsets'], 1)

    def test_onset_matching_is_independent_and_one_to_one(self):
        lookup = {0: (0, 60, 1), 1: (1, 61, 2), 2: (2, 62, 3), 3: (0, 90, 1)}
        occs = {0: [{0, 1, 2}]}
        plan = [{'rep_label': 0, 'midi_indices': {1, 2}},
                {'rep_label': 0, 'midi_indices': {3}},
                {'rep_label': 0, 'midi_indices': {0}},
                {'rep_label': 1, 'midi_indices': {0}}]
        result = E.SOFT.motif_onset_metrics(plan, occs, lookup)
        self.assertEqual([r['onset_match'] for r in result['rows']], [False, True, False, False])
        self.assertEqual(result['onset_coverage'], 1)
        self.assertEqual(result['onset_precision'], .25)

    def test_part_windows_overlap_and_multi_duration(self):
        piece = {'measures': [{'start': 0, 'notes': [
            {'midi_idx': 0, 'part': 0, 'start': 0, 'dur': 3},
            {'midi_idx': 1, 'part': 1, 'start': 0, 'dur': 1},
            {'midi_idx': 2, 'part': 0, 'start': 2, 'dur': 1}]}]}
        args = E.parse_args(['--include-overlap', '--duration-mode', 'all-occurrences'])
        candidates = E.candidate_rows('part-time-window', piece, 0, self.occs, {}, self.lookup,
                                      [0, 1, 2], np.eye(3), args)
        self.assertTrue(any(row['midi_indices'] == {0, 2} for row in candidates))
        self.assertFalse(any(1 in row['midi_indices'] and len(row['midi_indices']) > 1 for row in candidates))
        # Inclusion of query occurrences is applied to the ranked pool.
        q = np.array([1., 0., 0.])
        query_occ = [frozenset({0})]
        ranked = E.SOFT.retrieve_from_candidates(0, candidates, q, query_occ, False, E.HARD._kernel_args(args))
        excluded = E.SOFT.retrieve_from_candidates(0, candidates, q, query_occ, True, E.HARD._kernel_args(args))
        self.assertEqual(len(ranked) - len(excluded), 1)


if __name__ == '__main__':
    unittest.main()
