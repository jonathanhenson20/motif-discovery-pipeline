"""Checks for part-specific REF-duration retrieval candidates."""
import unittest
import numpy as np
import pattern_retrieval as PR


class PartTimeCandidatesTest(unittest.TestCase):
    def setUp(self):
        # Deliberately unsorted, with simultaneous notes and interleaved parts.
        self.piece = {'measures': [
            {'start': 0, 'notes': [
                {'midi_idx': 2, 'part': 0, 'start': 1, 'dur': 1},
                {'midi_idx': 0, 'part': 0, 'start': 0, 'dur': 1},
                {'midi_idx': 3, 'part': 1, 'start': .5, 'dur': 1},
                {'midi_idx': 1, 'part': 0, 'start': 0, 'dur': 1}]},
            {'start': 2, 'notes': [
                {'midi_idx': 4, 'part': 0, 'start': 0, 'dur': 1},
                {'midi_idx': 5, 'part': 1, 'start': 0, 'dur': 1}]}]}
        self.ordered = [0, 1, 3, 2, 4, 5]
        self.emb = np.array([[m, m * 10] for m in self.ordered], dtype=float)

    def test_membership_boundaries_and_pooling(self):
        rows = list(PR.part_time_candidates(self.piece, self.ordered, self.emb, 2))
        self.assertEqual([(r['part'], r['midi_indices']) for r in rows], [
            (0, {0, 1, 2}), (0, {2, 4}), (0, {4}), (1, {3, 5}), (1, {5})])
        for row in rows:
            mids = sorted(row['midi_indices'])
            np.testing.assert_allclose(row['embedding'], [np.mean(mids), 10*np.mean(mids)])
            self.assertEqual(row['window_end'] - row['window_start'], 2)

    def test_stride_is_per_part_and_per_distinct_onset(self):
        rows = list(PR.part_time_candidates(self.piece, self.ordered, self.emb, 2, 2))
        self.assertEqual([(r['part'], r['window_start']) for r in rows],
                         [(0, 0), (0, 2), (1, .5)])

    def test_missing_embeddings_are_not_pooled(self):
        ordered = self.ordered[:-1]
        rows = list(PR.part_time_candidates(self.piece, ordered, self.emb[:-1], 2))
        self.assertFalse(any(5 in r['midi_indices'] for r in rows))

    def test_reference_duration_uses_offsets_and_fallback(self):
        lookup = {0: (0, 60, 1), 1: (1, 62, 3), 2: (4, 64, 8)}
        occurrences = {0: [frozenset({0, 1}), frozenset({2})]}
        self.assertEqual(PR.reference_duration(0, occurrences, {0: {2}}, lookup), 4)
        self.assertEqual(PR.reference_duration(0, occurrences, {}, lookup), 3)


if __name__ == '__main__':
    unittest.main()
