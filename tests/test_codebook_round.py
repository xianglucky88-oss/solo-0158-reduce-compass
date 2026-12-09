"""Regression tests for distributed weighted codebook fitting.

Runs with the standard library only::

    python3 -B -m unittest tests.test_codebook_round -v
    python3 -B tests/test_codebook_round.py
"""
import os
import sys
import unittest
from math import isclose

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from reducecompass import (  # noqa: E402
    Codebook,
    CodebookEndpoint,
    CodebookRound,
    codebook_round,
    encode_rows,
    fit_codebook,
    nearest_code,
    update_codebook,
)
from reducecompass.link import Link  # noqa: E402
from reducecompass.topology import Topology  # noqa: E402


def close(a, b, tol=1e-12):
    return isclose(a, b, rel_tol=0.0, abs_tol=tol)


INITIAL = [(0.0, 0.0), (10.0, 0.0), (0.0, 10.0), (100.0, 100.0)]
ENDPOINTS = [
    CodebookEndpoint(0, [(1.0, 0.0), (0.0, 1.0), (10.0, 0.0), (5.0, 5.0)],
                     [2.0, 3.0, 1.0, 0.0]),
    CodebookEndpoint(1, [(0.0, 10.0), (1.0, 1.0), (2.0, 0.0), (100.0, 100.0)],
                     [4.0, 1.0, 2.0, 0.0]),
]
EXPECTED_BOOK = [(7.0 / 8.0, 4.0 / 8.0), (10.0, 0.0), (0.0, 10.0), (100.0, 100.0)]
EXPECTED_MSE = 6.875 / 13.0


class EncodingTests(unittest.TestCase):
    def test_tie_resolves_to_smaller_index(self):
        self.assertEqual(nearest_code((0.0, 0.0), [(1.0, 0.0), (-1.0, 0.0)]), 0)
        # Tied words are indices 1 and 2; the smaller tied index wins.
        self.assertEqual(
            nearest_code((5.0, 5.0), [(100.0, 100.0), (10.0, 0.0), (0.0, 10.0)]), 1)

    def test_unique_nearest(self):
        self.assertEqual(nearest_code((9.0, 0.0), [(0, 0), (10, 0), (0, 10)]), 1)

    def test_encode_rows_matches_nearest(self):
        codes = encode_rows([(1.0, 0.0), (0.0, 10.0), (5.0, 5.0)], INITIAL)
        self.assertEqual(codes, (0, 2, 0))
        for row, code in zip([(1.0, 0.0), (0.0, 10.0), (5.0, 5.0)], codes):
            self.assertEqual(code, nearest_code(row, INITIAL))

    def test_codebook_indexing_and_shape(self):
        book = Codebook(INITIAL)
        self.assertEqual((book.size, book.width), (4, 2))
        self.assertEqual(book[0], (0.0, 0.0))
        self.assertEqual(len(book), 4)


class UpdateMathTests(unittest.TestCase):
    def test_weighted_centroid_minimizes_group_error(self):
        new_book = update_codebook(
            [(0.0, 0.0), (10.0, 0.0)],
            [(1.0, 0.0), (3.0, 2.0)],
            [1.0, 3.0],
            codes=(0, 0),
        )
        # Weighted mean: (1*1 + 3*3)/4 = 2.5 ; (0 + 3*2)/4 = 1.5
        self.assertTrue(close(new_book[0][0], 2.5))
        self.assertTrue(close(new_book[0][1], 1.5))
        # Untouched word keeps its old value.
        self.assertEqual(new_book[1], (10.0, 0.0))

    def test_zero_mass_word_keeps_old_value(self):
        book = update_codebook(
            [(1.0, 1.0), (2.0, 2.0)],
            [(1.0, 1.0), (2.0, 2.0)],
            [0.0, 0.0],
        )
        self.assertEqual([tuple(word) for word in book.vectors], [(1.0, 1.0), (2.0, 2.0)])

    def test_distributed_round_matches_centralized_update(self):
        result = codebook_round(INITIAL, ENDPOINTS)
        central = update_codebook(
            INITIAL,
            ENDPOINTS[0].embeddings + ENDPOINTS[1].embeddings,
            ENDPOINTS[0].weights + ENDPOINTS[1].weights,
        )
        for got, expected in zip(result.codebook.vectors, central.vectors):
            self.assertTrue(all(close(a, b) for a, b in zip(got, expected)))


class RoundResultTests(unittest.TestCase):
    def setUp(self):
        self.result = codebook_round(INITIAL, ENDPOINTS, revision=4,
                                     topology=Topology.mesh(2))

    def test_new_codebook_values_and_fallback(self):
        for got, expected in zip(self.result.codebook.vectors, EXPECTED_BOOK):
            self.assertTrue(all(close(a, b) for a, b in zip(got, expected)),
                            f'{got} != {expected}')

    def test_initial_assignment_uses_initial_book_and_tie_rule(self):
        self.assertEqual(self.result.initial_codes, ((0, 0, 1, 0), (2, 0, 0, 3)))

    def test_published_codes_are_nearest_under_new_codebook(self):
        for rank, shard in enumerate(ENDPOINTS):
            self.assertEqual(self.result.codes[rank],
                             encode_rows(shard.embeddings, self.result.codebook))

    def test_batch_weighted_mse_matches_recomputation(self):
        self.assertTrue(close(self.result.mean_squared_error, EXPECTED_MSE))
        total_sse = 0.0
        total_w = 0.0
        for shard, codes in zip(self.result.endpoints, self.result.codes):
            for row, weight, code in zip(shard.embeddings, shard.weights, codes):
                word = self.result.codebook[code]
                total_sse += weight * sum((a - b) ** 2 for a, b in zip(row, word))
                total_w += weight
        self.assertTrue(close(self.result.mean_squared_error, total_sse / total_w))

    def test_all_endpoints_share_one_identical_codebook(self):
        self.assertEqual(self.result.ranks, 2)
        self.assertIsInstance(self.result.codebook, Codebook)
        self.assertTrue(self.result.agreement.within_tolerance)

    def test_result_aliases(self):
        self.assertTrue(close(self.result.mse, EXPECTED_MSE))
        self.assertEqual(self.result.encodings, self.result.codes)
        self.assertEqual(self.result.codes_at(1), self.result.codes[1])
        self.assertEqual(len(self.result), 4)
        self.assertEqual(self.result[3], EXPECTED_BOOK[3])


class CommunicationScalingTests(unittest.TestCase):
    def test_traffic_independent_of_sample_count(self):
        small = codebook_round(INITIAL, ENDPOINTS, topology=Topology.mesh(2))

        def scaled(factor):
            return codebook_round(
                INITIAL,
                [CodebookEndpoint(0, ENDPOINTS[0].embeddings * factor,
                                  ENDPOINTS[0].weights * factor),
                 CodebookEndpoint(1, ENDPOINTS[1].embeddings * factor,
                                  ENDPOINTS[1].weights * factor)],
                topology=Topology.mesh(2))

        large = scaled(16)
        self.assertEqual(small.sample_count, 8)
        self.assertEqual(large.sample_count, 128)
        self.assertEqual(small.traffic.stat_width, 4 * (2 + 1))
        self.assertEqual(large.traffic.stat_width, 12)
        self.assertEqual(large.bytes_on_links, small.bytes_on_links)
        self.assertEqual(large.ticks, small.ticks)
        for left, right in zip(small.codebook.vectors, large.codebook.vectors):
            self.assertTrue(all(close(a, b) for a, b in zip(left, right)))

    def test_traffic_grows_with_endpoint_count(self):
        two = codebook_round(INITIAL, ENDPOINTS, topology=Topology.mesh(2))
        four = codebook_round(
            INITIAL,
            [CodebookEndpoint(i, ENDPOINTS[i % 2].embeddings, ENDPOINTS[i % 2].weights)
             for i in range(4)],
            topology=Topology.mesh(4))
        self.assertEqual(four.ranks, 4)
        self.assertNotEqual(four.bytes_on_links, two.bytes_on_links)

    def test_algorithms_agree(self):
        for algorithm in ('ring', 'tree'):
            result = codebook_round(INITIAL, ENDPOINTS, algorithm=algorithm)
            self.assertTrue(result.agreement.within_tolerance, algorithm)
            for got, expected in zip(result.codebook.vectors, EXPECTED_BOOK):
                self.assertTrue(all(close(a, b) for a, b in zip(got, expected)), algorithm)
        four = [CodebookEndpoint(i, ENDPOINTS[0].embeddings, ENDPOINTS[0].weights)
                for i in range(4)]
        for algorithm in ('ring', 'doubling', 'tree'):
            result = codebook_round(INITIAL, four, algorithm=algorithm,
                                    topology=Topology.mesh(4))
            self.assertTrue(result.agreement.within_tolerance, algorithm)

    def test_doubling_rejects_non_power_of_two(self):
        three = ENDPOINTS + [CodebookEndpoint(2, ENDPOINTS[0].embeddings,
                                               ENDPOINTS[0].weights)]
        with self.assertRaises(ValueError):
            codebook_round(INITIAL, three, algorithm='doubling',
                            topology=Topology.mesh(3))

    def test_disconnected_topology_rejected(self):
        topology = Topology(2, (Link(0, 1, 8, 1),))
        with self.assertRaises(ValueError):
            codebook_round(INITIAL, ENDPOINTS, topology=topology)


class ValidationAndEntryTests(unittest.TestCase):
    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            Codebook([])
        with self.assertRaises(ValueError):
            Codebook([[1.0, 2.0], [3.0]])
        with self.assertRaises(ValueError):
            CodebookEndpoint(0, [[1.0, 2.0]], [1.0, 2.0])
        with self.assertRaises(ValueError):
            CodebookEndpoint(0, [[1.0, 2.0]], [-1.0])
        with self.assertRaises(ValueError):
            codebook_round(INITIAL, [], )
        with self.assertRaises(ValueError):
            codebook_round(INITIAL, ENDPOINTS, topology=Topology.mesh(3))
        with self.assertRaises(ValueError):
            codebook_round(INITIAL, ENDPOINTS, revision=-1)
        with self.assertRaises(ValueError):
            codebook_round(
                [(0.0, 0.0)], [CodebookEndpoint(0, [[1.0]], [1.0])])

    def test_pair_form_and_class_wrapper_and_alias(self):
        result = codebook_round(
            [(0.0,), (10.0,)],
            [([[1.0], [2.0], [9.0]], [1.0, 1.0, 1.0])])
        self.assertTrue(close(result.codebook[0][0], 1.5))
        self.assertTrue(close(result.codebook[1][0], 9.0))

        runner = CodebookRound(INITIAL, revision=3)
        via_class = runner.run(ENDPOINTS)
        via_call = CodebookRound(INITIAL)(ENDPOINTS)
        via_alias = fit_codebook(INITIAL, ENDPOINTS)
        self.assertEqual(via_class.revision, 3)
        self.assertTrue(close(via_call.mean_squared_error, EXPECTED_MSE))
        self.assertTrue(close(via_alias.mean_squared_error, EXPECTED_MSE))

    def test_all_zero_weight_batch_is_well_defined(self):
        result = codebook_round(
            [(1.0, 1.0), (2.0, 2.0)],
            [CodebookEndpoint(0, [(1.0, 1.0), (2.0, 2.0)], [0.0, 0.0]),
             CodebookEndpoint(1, [(1.0, 1.0)], [0.0])])
        self.assertEqual([tuple(word) for word in result.codebook.vectors],
                         [(1.0, 1.0), (2.0, 2.0)])
        self.assertEqual(result.mean_squared_error, 0.0)
        self.assertEqual(result.codes, ((0, 1), (0,)))


if __name__ == '__main__':
    unittest.main(verbosity=2)
