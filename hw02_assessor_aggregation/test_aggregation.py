"""Check the algorithms on small examples and the reference RTE experiment."""

import unittest
from collections import Counter
from itertools import combinations

import numpy as np

from aggregation import (
    Votes,
    control_weights,
    dawid_skene,
    majority,
    peer_weights,
    predict,
    weighted,
)
from experiment import aggregate, expected_correct, load_data, metrics


class AggregationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.votes = Votes(
            np.array([[0, 1, 2], [0, 1, 2], [0, 1, 2]]),
            np.array([[1, 1, 0], [1, 0, 1], [0, 0, 0]]),
        )

    def test_invalid_votes(self) -> None:
        for workers, labels in [([1, 1], [0, 1]), ([1], [2]), ([1], [0, 1])]:
            with self.subTest(workers=workers, labels=labels):
                with self.assertRaises(ValueError):
                    Votes(np.array([workers]), np.array([labels]))

    def test_ties(self) -> None:
        scores = np.array([0.25, 0.5, 0.5, 0.75])
        flips = np.array([1, 0, 1, 0])
        np.testing.assert_array_equal(predict(scores, flips), [0, 0, 1, 1])
        np.testing.assert_array_equal(expected_correct(scores, flips), [0, 0.5, 0.5, 0])

    def test_equal_weights(self) -> None:
        result = weighted(self.votes, np.ones_like(self.votes.label, dtype=float))
        np.testing.assert_allclose(result, majority(self.votes))

    def test_weight_changes_winner(self) -> None:
        weights = np.array([[0.2, 0.2, 0.6]] * 3)
        np.testing.assert_allclose(weighted(self.votes, weights), [0.4, 0.8, 0])

    def test_current_item_cannot_change_its_own_weights(self) -> None:
        weights = peer_weights(self.votes)
        np.testing.assert_allclose(weights[0], [2 / 3, 0.5, 2 / 3])
        changed = self.votes.label.copy()
        changed[0] = [0, 0, 1]
        other = peer_weights(Votes(self.votes.worker, changed))
        np.testing.assert_array_equal(other[0], weights[0])

    def test_single_item_gives_neutral_weights(self) -> None:
        votes = Votes(self.votes.worker[:1], self.votes.label[:1])
        np.testing.assert_allclose(peer_weights(votes), 0.5)

    def test_controls_ignore_test_votes_and_unseen_workers(self) -> None:
        votes = Votes(np.array([[0, 1], [1, 2]]), np.array([[1, 0], [1, 0]]))
        weights = control_weights(votes, np.array([0]), np.array([1]))
        np.testing.assert_allclose(weights, [[2 / 3, 1 / 3], [1 / 3, 0.5]])

    def test_ds_symmetric_unanimous_groups(self) -> None:
        votes = Votes(
            np.tile([0, 1, 2], (20, 1)), np.repeat([[0] * 3, [1] * 3], 10, axis=0)
        )
        scores, _ = dawid_skene(votes)
        self.assertTrue(np.all(scores[:10] < 0.01))
        np.testing.assert_allclose(scores[:10], 1 - scores[10:])

    def test_ds_recovers_a_systematic_inverter(self) -> None:
        truth = np.arange(60) % 2
        labels = np.column_stack([truth, truth, truth, 1 - truth])
        labels[0, :2] = 1
        votes = Votes(np.tile(np.arange(4), (60, 1)), labels)
        self.assertGreater(majority(votes)[0], 0.5)
        score, _ = dawid_skene(votes)
        self.assertLess(score[0], 0.5)

    def test_ds_reports_failed_convergence(self) -> None:
        with self.assertRaises(RuntimeError):
            dawid_skene(self.votes, max_iter=1)

    def test_column_order(self) -> None:
        other = Votes(self.votes.worker[:, ::-1], self.votes.label[:, ::-1])
        first, _ = aggregate(self.votes)
        second, _ = aggregate(other)
        for key in first:
            np.testing.assert_allclose(first[key], second[key])

    def test_metrics(self) -> None:
        acc, f1, *counts = metrics(np.array([0, 0, 0, 1, 1]), np.array([0, 1, 0, 0, 1]))
        self.assertEqual(counts, [2, 1, 1, 1])
        self.assertAlmostEqual(acc, 0.6)
        self.assertAlmostEqual(f1, (2 / 3 + 0.5) / 2)


class CorpusTest(unittest.TestCase):
    def test_batch_structure(self) -> None:
        data = load_data()
        self.assertEqual(data.votes.size, 164)
        self.assertEqual(data.votes.label.shape, (800, 10))
        self.assertEqual(Counter(data.batch), dict.fromkeys(range(40), 20))
        for group in range(40):
            workers = data.votes.worker[data.batch == group]
            self.assertTrue((workers == workers[0]).all())

    def test_reference_majority(self) -> None:
        data = load_data()
        scores = majority(data.votes)
        self.assertEqual((scores == 0.5).sum(), 65)
        self.assertAlmostEqual(expected_correct(scores, data.gold).mean(), 0.896875)

    def test_aggregation_without_ties_on_odd_subsets(self) -> None:
        # Enumerate all 120 three-vote panels, independently of Monte Carlo.
        data = load_data()
        correct = []
        for panel in combinations(range(10), 3):
            vote = data.votes.label[:, panel].sum(axis=1) >= 2
            correct.append(np.mean(vote == data.gold))
        hits = (data.votes.label == data.gold[:, None]).sum(axis=1)
        prob = hits * (hits - 1) * (hits - 2 + 3 * (10 - hits)) / (10 * 9 * 8)
        self.assertAlmostEqual(np.mean(correct), np.mean(prob))


if __name__ == "__main__":
    unittest.main()
