"""Behaviour checks for the sharded Sparsemax round.

Runs with the standard library only::

    python3 -B tests/test_sparsemax.py
    python3 -m unittest discover -s tests -v

or under pytest if available.
"""

import os
import random
import sys
import unittest
from math import fsum, isclose

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import reducecompass as rc
from reducecompass import sparsemax as sm


def canonical(z):
    return sm.sparsemax_parts(z)


def random_partition(k, w, rng):
    if w == 1:
        return [tuple(range(k))]
    if k == 1:
        shards = [()] * w
        shards[0] = (0,)
        return shards
    cuts = sorted(rng.sample(range(1, k), min(w - 1, k - 1)))
    bounds = [0] + cuts + [k]
    shards = [tuple(range(bounds[i], bounds[i + 1])) for i in range(len(bounds) - 1)]
    while len(shards) < w:
        shards.append(())
    return shards[:w]


class TestSparsemaxMath(unittest.TestCase):
    def test_hand_computed_cases(self):
        _t, sup, p = canonical([3.0])
        self.assertEqual(p, (1.0,))
        _t, sup, p = canonical([3.0, 2.0, 1.0])
        self.assertEqual((sup, p), ((0,), (1.0, 0.0, 0.0)))
        _t, sup, p = canonical([2.0, 2.0, 0.0])
        self.assertEqual(sup, (0, 1))
        self.assertTrue(all(isclose(a, b, abs_tol=1e-15)
                            for a, b in zip(p, (0.5, 0.5, 0.0))))
        _t, _sup, p = canonical([0.0] * 5)
        self.assertTrue(all(isclose(x, 0.2, abs_tol=1e-15) for x in p))
        self.assertAlmostEqual(fsum(p), 1.0, delta=1e-12)

    def test_permutation_invariant(self):
        rng = random.Random(7)
        for _ in range(100):
            k = rng.randint(1, 20)
            z = [rng.uniform(-6, 6) for _ in range(k)]
            _t1, _s1, p1 = canonical(z)
            perm = list(range(k))
            rng.shuffle(perm)
            _t2, _s2, p2 = canonical([z[c] for c in perm])
            remapped = [0.0] * k
            for new_c, old_c in enumerate(perm):
                remapped[old_c] = p2[new_c]
            for a, b in zip(p1, remapped):
                self.assertAlmostEqual(a, b, delta=1e-12)

    def test_gradient_and_loss_conventions(self):
        z = [5.0, 4.5, 0.0, -2.0]
        out = sm.sparsemax_loss_and_gradient(z, 2)
        _t, _sup, p = canonical(z)
        self.assertAlmostEqual(out.squared_loss,
                               0.5 * fsum((p[c] - (1 if c == 2 else 0)) ** 2
                                          for c in range(len(z))), delta=1e-14)
        self.assertEqual(out.gradient,
                         tuple(p[c] - (1 if c == 2 else 0) for c in range(len(z))))
        # Exact Jacobian VJP agrees with finite differences of the squared loss.
        eps = 1e-6
        for c in range(len(z)):
            def loss(zz):
                pp = sm.sparsemax(zz)
                return 0.5 * fsum((pp[i] - (1 if i == 2 else 0)) ** 2 for i in range(len(zz)))
            zp, zm = z[:], z[:]
            zp[c] += eps
            zm[c] -= eps
            fd = (loss(zp) - loss(zm)) / (2 * eps)
            self.assertAlmostEqual(out.jacobian_gradient[c], fd, delta=2e-7)


class TestShardedRound(unittest.TestCase):
    def assert_matches_oracle(self, n, k, w, seed):
        rng = random.Random(seed)
        sample_ids = tuple(range(1000, 1000 + n))
        labels = [rng.randrange(k) for _ in range(n)]
        shards = random_partition(k, w, rng)
        rows = [[rng.uniform(-5, 5) for _ in range(k)] for _ in range(n)]
        oracle = sm.centralized_sparsemax(rows, labels)
        rnd = rc.SparsemaxRound(sample_ids, dict(zip(sample_ids, labels)), shards,
                                bisect_iterations=56, refine_iterations=4)
        for worker, classes in enumerate(shards):
            rnd.submit(worker, {sid: [rows[i][c] for c in classes]
                               for i, sid in enumerate(sample_ids)})
        result = rnd.publish()
        self.assertIs(rnd.latest, result)
        gg = result.global_gradients()
        for i, sid in enumerate(sample_ids):
            for c in range(k):
                self.assertAlmostEqual(gg[i][c], oracle.gradients[i][c], delta=1e-9)
            for worker, classes in enumerate(shards):
                for c in classes:
                    self.assertAlmostEqual(result.gradients.at(worker, sid, c),
                                           oracle.gradients[i][c], delta=1e-9)
        self.assertAlmostEqual(result.loss, oracle.loss, delta=1e-9)
        self.assertAlmostEqual(result.fy_loss, oracle.fy_loss, delta=1e-8)
        self.assertAlmostEqual(result.paper_loss, oracle.paper_loss, delta=1e-8)
        self.assertEqual(result.trace.max_width, 5 * n)
        return result, oracle, shards, rows, labels

    def test_random_configurations(self):
        seed = 0
        for n in (1, 3):
            for k in (1, 2, 5, 12):
                for w in (1, 2, 4):
                    self.assert_matches_oracle(n, k, w, seed)
                    seed += 1
        # More workers than classes exercises empty shards.
        self.assert_matches_oracle(3, 2, 5, 77)

    def test_hand_computed_routing(self):
        result = rc.run_sparsemax_round(
            (0,), (1,), ((0, 1), (2,)), {0: [[2.0, 1.0]], 1: [[0.0]]})
        # z=[2,1,0], y=1 -> tau=1, p=[1,0,0], grad=[1,-1,0], squared loss 1.
        self.assertAlmostEqual(result.loss, 1.0, delta=1e-12)
        self.assertEqual(result.gradients[0][0], (1.0, -1.0))
        self.assertEqual(result.gradients[1][0], (0.0,))
        self.assertEqual(result.worker_gradients[0][0], (1.0, -1.0))
        self.assertEqual(result.grads[0], (1.0, -1.0, 0.0))

    def test_permutation_and_reassignment(self):
        rng = random.Random(2024)
        n, k = 6, 9
        rows = [[rng.uniform(-4, 4) for _ in range(k)] for _ in range(n)]
        labels = [rng.randrange(k) for _ in range(n)]
        base_shards = ((0, 1, 2), (3, 4), (5, 6, 7, 8))
        base = rc.run_sparsemax_round(tuple(range(n)), labels, base_shards,
                                      rc.shard_scores(rows, base_shards))
        perm = list(range(k))
        rng.shuffle(perm)
        inverse = [0] * k
        for new_id, old_id in enumerate(perm):
            inverse[old_id] = new_id
        new_rows = [[row[old] for old in perm] for row in rows]
        new_labels = [inverse[y] for y in labels]
        new_shards = random_partition(k, 5, rng)
        moved = rc.run_sparsemax_round(tuple(range(n)), new_labels, new_shards,
                                       rc.shard_scores(new_rows, new_shards))
        worst = 0.0
        for i in range(n):
            remapped = [0.0] * k
            for new_id, old_id in enumerate(perm):
                remapped[old_id] = moved.global_gradients()[i][new_id]
            for c in range(k):
                worst = max(worst, abs(remapped[c] - base.global_gradients()[i][c]))
        self.assertLess(worst, 1e-9)
        self.assertAlmostEqual(moved.loss, base.loss, delta=1e-9)

    def test_message_width_independent_of_class_count(self):
        n, w = 4, 4
        widths, bytes_total = {}, {}
        for k in (8, 64, 256, 1024):
            shards = tuple(tuple(range(j * k // w, (j + 1) * k // w)) for j in range(w))
            rows = [[((i * 13 + c * 7) % 17) - 8 + 0.07 * ((c * 3) % 5)
                     for c in range(k)] for i in range(n)]
            result = rc.run_sparsemax_round(
                tuple(range(n)), tuple(i % k for i in range(n)), shards,
                rc.shard_scores(rows, shards), bisect_iterations=30, refine_iterations=3)
            widths[k] = result.trace.max_width
            bytes_total[k] = result.trace.total_bytes
            for message in result.trace.messages:
                self.assertLessEqual(message.width, 5 * n)
        self.assertEqual(set(widths.values()), {5 * n})
        self.assertEqual(len(set(bytes_total.values())), 1)

    def test_completeness_gate_and_validation(self):
        samples, labels, shards = (0, 1), (0, 1), ((0,), (1,))
        rows = [(1.0, 2.0), (3.0, 4.0)]
        rnd = rc.SparsemaxRound(samples, labels, shards)
        rnd.submit(0, [row[0] for row in rows])
        self.assertEqual(rnd.missing, (1,))
        with self.assertRaises(ValueError):
            rnd.publish()
        self.assertIsNone(rnd.latest)
        rnd.submit(1, [row[1] for row in rows])
        self.assertTrue(rnd.publish().loss >= 0.0)
        with self.assertRaises(ValueError):
            rc.SparsemaxRound((0,), (0,), ((0,), (2,)))      # class gap
        with self.assertRaises(ValueError):
            rc.SparsemaxRound((0,), (0,), ((0, 1), (1,)))    # duplicate ownership
        with self.assertRaises(ValueError):
            rc.SparsemaxRound((0, 1), (0,), ((0, 1),))       # labels misaligned
        bad = rc.SparsemaxRound((0,), (0,), ((0, 1),))
        with self.assertRaises(ValueError):
            bad.submit(0, [1.0])                              # wrong width
        with self.assertRaises(ValueError):
            bad.submit(0, [[1.0, float('inf')]])             # non-finite
        bad.submit(0, [[1.0, 2.0]])
        bad.submit(0, [[1.0, 2.0]])                           # idempotent retry
        with self.assertRaises(ValueError):
            bad.submit(0, [[1.0, 3.0]])                       # conflicting retry

    def test_alternative_names_and_import_paths(self):
        self.assertIs(rc.ShardedSparsemax, rc.SparsemaxRound)
        self.assertIs(rc.SparsemaxSession, rc.SparsemaxRound)
        self.assertIs(rc.SparsemaxCoordinator, rc.SparsemaxRound)
        self.assertTrue(callable(rc.sparsemax_loss_and_grad))
        import reducecompass.sparse_round as shim
        self.assertIs(shim.SparsemaxRound, rc.SparsemaxRound)
        # Alternative keyword names construct the same round.
        rnd = rc.SparsemaxRound(valid_samples=(0,), targets=(0,),
                                class_plan=((0, 1),))
        rnd.submit(0, [[1.0, 2.0]])
        result = rnd.publish()
        self.assertAlmostEqual(result.loss, 1.0, delta=1e-12)


if __name__ == '__main__':
    unittest.main(verbosity=2)
