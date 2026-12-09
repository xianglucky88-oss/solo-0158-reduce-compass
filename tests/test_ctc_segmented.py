"""Behavioral tests for the segmented distributed CTC runtime.

Run with either::

    cd /workspace && python3 -B -m unittest discover -s tests -v
    cd /workspace && python3 -B -m pytest tests

The tests embed an exhaustive frame-path oracle (small inputs only) so the
production CTC math is checked against the definition of CTC rather than against
another implementation.
"""

import math
import os
import random
import sys
import unittest
from itertools import product

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from reducecompass import (  # noqa: E402
    CtcRound,
    CtcRoundRejected,
    Recording,
    Segment,
    Wire,
    ctc_loss_and_grad,
    run_ctc_batch,
    segments_for_recording,
    split_frames,
)
from reducecompass.ctc import CtcInfeasible, ctc_nll  # noqa: E402
import reducecompass.distributed_ctc as distributed_ctc  # noqa: E402
import reducecompass.ctc_distributed as ctc_distributed  # noqa: E402


# ---------------------------------------------------------------------------
# Exhaustive oracle: enumerate every frame-label sequence, apply the CTC
# collapse map (collapse equal adjacent frame symbols *including blank*, then
# drop blanks), and accumulate exact probabilities / posterior gradients.
# ---------------------------------------------------------------------------

def _softmax_probs(row):
    top = max(row)
    exps = [math.exp(v - top) for v in row]
    total = sum(exps)
    return [v / total for v in exps]


def _collapse(path, blank):
    collapsed = []
    for symbol in path:
        if not collapsed or collapsed[-1] != symbol:
            collapsed.append(symbol)
    return tuple(symbol for symbol in collapsed if symbol != blank)


def brute_force_ctc(scores, target, blank=0):
    t_count = len(scores)
    class_count = len(scores[0])
    probs = [_softmax_probs(row) for row in scores]
    posterior = [[0.0] * class_count for _ in range(t_count)]
    total = 0.0
    for path in product(range(class_count), repeat=t_count):
        if _collapse(path, blank) != tuple(target):
            continue
        path_prob = 1.0
        for t, class_id in enumerate(path):
            path_prob *= probs[t][class_id]
        total += path_prob
        for t, class_id in enumerate(path):
            posterior[t][class_id] += path_prob
    if total <= 0.0:
        return math.inf, None
    nll = -math.log(total)
    gradient = [
        [probs[t][c] - posterior[t][c] / total for c in range(class_count)]
        for t in range(t_count)
    ]
    return nll, gradient


def make_scores(rng, frames, classes, scale=1.5):
    return [[rng.uniform(-scale, scale) for _ in range(classes)] for _ in range(frames)]


def partition_ranges(frames, pieces, rng):
    if pieces == 1:
        return [(0, frames)]
    cuts = sorted(rng.sample(range(1, frames), pieces - 1))
    ranges = []
    start = 0
    for cut in cuts + [frames]:
        ranges.append((start, cut))
        start = cut
    return ranges


class TestReferenceCtcMath(unittest.TestCase):
    def test_matches_exhaustive_oracle(self):
        rng = random.Random(20261209)
        checked = 0
        for _ in range(600):
            classes = rng.randint(2, 4)
            length = rng.randint(1, 3)
            frames = rng.randint(1, 6)
            target = [rng.randrange(1, classes) for _ in range(length)]
            scores = make_scores(rng, frames, classes)
            expected_nll, expected_grad = brute_force_ctc(scores, target)
            if math.isinf(expected_nll):
                with self.assertRaises(CtcInfeasible):
                    ctc_loss_and_grad(scores, target)
                continue
            result = ctc_loss_and_grad(scores, target)
            self.assertAlmostEqual(result.loss, expected_nll, places=9)
            self.assertEqual(len(result.gradients), frames)
            max_error = 0.0
            for t in range(frames):
                for c in range(classes):
                    max_error = max(max_error, abs(result.gradients[t][c] - expected_grad[t][c]))
            self.assertLess(max_error, 1e-8)
            checked += 1
        self.assertGreater(checked, 200)

    def test_hand_cases(self):
        # Uniform scores, T=2, binary alphabet, target [1]: 3 of 4 paths match.
        scores = [[0.0, 0.0], [0.0, 0.0]]
        result = ctc_loss_and_grad(scores, [1])
        self.assertAlmostEqual(result.loss, -math.log(0.75), places=12)
        # T=3 target [1,1]: exactly the path (1, blank, 1).
        scores = [[0.0, 0.0]] * 3
        result = ctc_loss_and_grad(scores, [1, 1])
        self.assertAlmostEqual(result.loss, math.log(8.0), places=12)
        # Too few frames for a repeated target -> infeasible.
        with self.assertRaises(CtcInfeasible):
            ctc_loss_and_grad([[0.0, 0.0], [0.0, 0.0]], [1, 1])

    def test_finite_difference_gradient(self):
        rng = random.Random(42)
        scores = make_scores(rng, 4, 3, scale=0.8)
        target = [1, 2, 1]
        analytic = ctc_loss_and_grad(scores, target).gradients
        eps = 1e-6
        worst = 0.0
        for t in range(len(scores)):
            for c in range(3):
                plus = [row[:] for row in scores]
                minus = [row[:] for row in scores]
                plus[t][c] += eps
                minus[t][c] -= eps
                fd = (ctc_nll(plus, target) - ctc_nll(minus, target)) / (2 * eps)
                worst = max(worst, abs(fd - analytic[t][c]))
        self.assertLess(worst, 2e-5, "finite-difference gradient mismatch %.3e" % worst)

    def test_gradient_sums_to_zero_per_frame(self):
        # Softmax Jacobian structure implies sum_c dL/dz[t,c] == 0.
        rng = random.Random(7)
        result = ctc_loss_and_grad(make_scores(rng, 5, 4), [1, 2, 3, 1])
        for row in result.gradients:
            self.assertAlmostEqual(sum(row), 0.0, places=10)


class TestSegmentedInvariance(unittest.TestCase):
    def _random_batch(self, rng, recording_count=3):
        recordings = []
        full_scores = {}
        for r in range(recording_count):
            rid = "rec-%d" % r
            classes = rng.randint(3, 5)
            length = rng.randint(1, 4)
            frames = rng.randint(max(2, length), 18)
            target = tuple(rng.randrange(1, classes) for _ in range(length))
            # Ensure feasibility for repeated adjacent tokens.
            minimum = length + sum(1 for i in range(1, length) if target[i] == target[i - 1])
            frames = max(frames, minimum)
            recordings.append(Recording(rid, target, frames, classes=classes))
            full_scores[rid] = make_scores(rng, frames, classes)
        return recordings, full_scores

    def test_all_partitions_ownership_and_order_match_full(self):
        rng = random.Random(99)
        recordings, full_scores = self._random_batch(rng)
        reference = {
            spec.id: ctc_loss_and_grad(full_scores[spec.id], spec.transcript, spec.blank)
            for spec in recordings
        }
        for variant in range(40):
            all_segments = []
            layout_by_rid = {}
            worker_pool = ["w0", "w1", "w2", "w3"]
            for spec in recordings:
                frames = spec.frames
                pieces = rng.randint(1, min(4, frames))
                ranges = partition_ranges(frames, pieces, rng)
                # Assign distinct workers per recording (the spec rule); pool may
                # reuse workers across different recordings.
                chosen = rng.sample(worker_pool, min(pieces, len(worker_pool)))
                if pieces > len(chosen):  # pragma: no cover - pieces<=4, pool=4
                    chosen = [worker_pool[i % len(worker_pool)] for i in range(pieces)]
                layout = []
                for (start, end), worker in zip(ranges, chosen):
                    segment = Segment(spec.id, worker, start, end,
                                      tuple(tuple(row) for row in full_scores[spec.id][start:end]))
                    all_segments.append(segment)
                    layout.append((start, end, worker))
                layout_by_rid[spec.id] = layout
            rng.shuffle(all_segments)  # arrival order is arbitrary
            publication = run_ctc_batch(recordings, all_segments)

            self.assertEqual(publication.batch_size, len(recordings))
            expected_loss = sum(reference[spec.id].loss for spec in recordings) / len(recordings)
            self.assertAlmostEqual(publication.loss, expected_loss, places=10)

            for spec in recordings:
                rid = spec.id
                ref = reference[rid]
                self.assertAlmostEqual(publication.recording_losses[rid], ref.loss, places=10)
                for t in range(spec.frames):
                    unscaled = publication.recording_gradients[rid][t]
                    for c in range(spec.classes):
                        self.assertAlmostEqual(unscaled[c], ref.gradients[t][c], places=10)
                    # Published batch gradient carries the equal-recording weight 1/B.
                    for worker in publication.workers:
                        bundle = publication.gradients[worker]
                        if (rid, t) in bundle:
                            for c in range(spec.classes):
                                self.assertAlmostEqual(
                                    bundle[(rid, t)][c], ref.gradients[t][c] / len(recordings), places=10)
                            break

    def test_single_segment_is_identical_to_reference(self):
        scores = [[0.3, -0.7, 1.1], [0.9, 0.2, -0.4], [-1.0, 0.5, 0.8]]
        target = (1, 2)
        full = ctc_loss_and_grad(scores, target)
        publication = run_ctc_batch(
            [Recording("r", target, 3, classes=3)],
            [Segment("r", "only", 0, 3, scores)],
        )
        self.assertAlmostEqual(publication.loss, full.loss, places=12)
        self.assertAlmostEqual(publication.gradient("only", "r", 1)[2],
                               full.gradients[1][2], places=12)

    def test_original_frame_positions_are_preserved(self):
        rng = random.Random(5)
        scores = make_scores(rng, 10, 3)
        target = (1, 2, 1)
        publication = run_ctc_batch(
            [Recording("r", target, 10, classes=3)],
            [
                Segment("r", "a", 0, 4, scores[0:4]),
                Segment("r", "b", 4, 10, scores[4:10]),
            ],
        )
        keys_a = sorted(frame for (rid, frame) in publication.for_worker("a"))
        keys_b = sorted(frame for (rid, frame) in publication.for_worker("b"))
        self.assertEqual(keys_a, [0, 1, 2, 3])
        self.assertEqual(keys_b, [4, 5, 6, 7, 8, 9])
        full = ctc_loss_and_grad(scores, target)
        for frame in range(10):
            worker = "a" if frame < 4 else "b"
            self.assertEqual(publication.gradient(worker, "r", frame),
                             tuple(full.gradients[frame]))


class TestCommunicationAndLocality(unittest.TestCase):
    def _fixed_layout(self, frames):
        recordings = [
            Recording("speech-1", (1, 2, 3), frames, classes=5),
            Recording("speech-2", (2, 1), frames, classes=5),
        ]
        rng = random.Random(123)
        scores1 = make_scores(rng, frames, 5, scale=1.0)
        scores2 = make_scores(rng, frames, 5, scale=1.0)
        mid = frames // 2
        segments = [
            Segment("speech-1", "w0", 0, mid, scores1[:mid]),
            Segment("speech-1", "w1", mid, frames, scores1[mid:]),
            Segment("speech-2", "w1", 0, mid, scores2[:mid]),
            Segment("speech-2", "w2", mid, frames, scores2[mid:]),
        ]
        return recordings, segments, (scores1, scores2)

    def test_traffic_independent_of_frame_count(self):
        small = run_ctc_batch(*self._fixed_layout(6)[:2])
        large_recordings, large_segments, _ = self._fixed_layout(60)
        large = run_ctc_batch(large_recordings, large_segments)
        self.assertEqual(small.trace.payload_floats, large.trace.payload_floats)
        self.assertEqual(small.communication_bytes, large.communication_bytes)
        self.assertEqual(small.message_count, large.message_count)
        self.assertEqual(small.communication_summary()["boundary_widths"],
                         large.communication_summary()["boundary_widths"])
        # Raw score volume grows 10x while protocol traffic stays flat.
        self.assertEqual(small.communication_summary()["raw_score_floats"], 2 * 6 * 5)
        self.assertEqual(large.communication_summary()["raw_score_floats"], 2 * 60 * 5)
        self.assertLess(large.trace.payload_floats, 2 * 60 * 5)

    def test_boundary_payload_widths_follow_transcript_not_frames(self):
        publication = run_ctc_batch(*self._fixed_layout(40)[:2])
        widths_by_recording = {}
        for message in publication.trace.boundary_messages:
            widths_by_recording.setdefault(message.recording, set()).add(message.width)
        # L=3 -> S=7; L=2 -> S=5, regardless of T=40 and two segments each.
        self.assertEqual(widths_by_recording["speech-1"], {7})
        self.assertEqual(widths_by_recording["speech-2"], {5})
        for message in publication.trace.messages:
            self.assertEqual(len(message.values), message.width)
            if message.direction == "control":
                self.assertEqual(message.width, 1)
                self.assertLessEqual(message.values[0], 1e-9)  # log-likelihood <= 0
            else:
                self.assertIn(message.width, (5, 7))

    def test_trace_uses_wire_accounting(self):
        wire = Wire(header_bytes=8, entry_bytes=4)
        publication = run_ctc_batch(*self._fixed_layout(6)[:2], wire=wire)
        for message in publication.trace.messages:
            self.assertEqual(message.size_bytes, 8 + 4 * message.width)
        self.assertEqual(publication.communication_bytes,
                         sum(8 + 4 * m.width for m in publication.trace.messages))

    def test_raw_scores_and_gradients_not_in_wire_payloads(self):
        publication = run_ctc_batch(*self._fixed_layout(12)[:2])
        for message in publication.trace.messages:
            # Protocol payloads are DP rows: every finite entry is a log-domain
            # value (non-positive) or the scalar log-likelihood.
            for value in message.values:
                if math.isfinite(value):
                    self.assertLessEqual(value, 1e-9)
        # Gradients exist only in the per-worker publication bundles.
        self.assertTrue(publication.gradients["w0"][("speech-1", 0)])
        # No message object exposes score rows.
        for message in publication.trace.messages:
            self.assertFalse(hasattr(message, "scores"))


class TestRoundPublicationGating(unittest.TestCase):
    def _round(self, recordings=None, **kwargs):
        if recordings is None:
            recordings = [Recording("r1", (1, 2), 6, classes=3)]
        return CtcRound(recordings, **kwargs)

    def test_complete_round_publishes_and_bumps_revision(self):
        round_ = self._round()
        scores = make_scores(random.Random(1), 6, 3)
        round_.submit(Segment("r1", "w0", 0, 3, scores[:3]))
        round_.submit(Segment("r1", "w1", 3, 6, scores[3:]))
        self.assertEqual(round_.missing, ())
        publication = round_.publish()
        self.assertIs(round_.latest, publication)
        self.assertEqual(round_.revision, 1)
        # A successful publish closes the revision and clears pending input,
        # mirroring reducecompass.rounds.Rounds.
        self.assertEqual(round_._pending, {})

    def test_incomplete_round_does_not_publish(self):
        round_ = self._round()
        scores = make_scores(random.Random(1), 6, 3)
        round_.submit(Segment("r1", "w0", 0, 4, scores[:4]))  # covers only [0,4)
        self.assertEqual(round_.missing, ("r1",))
        with self.assertRaises(CtcRoundRejected) as context:
            round_.publish()
        codes = {problem.code for problem in context.exception.problems}
        self.assertIn("missing_tail", codes)
        self.assertIsNone(round_.latest)
        self.assertEqual(round_.revision, 0)
        # The round stays open: submit the missing tail and publish succeeds.
        round_.submit(Segment("r1", "w1", 4, 6, scores[4:]))
        publication = round_.publish()
        self.assertEqual(round_.revision, 1)
        self.assertIs(round_.latest, publication)

    def test_gap_and_overlap_and_unknown_and_double_worker_rejected(self):
        scores = make_scores(random.Random(2), 6, 3)
        with self.assertRaises(CtcRoundRejected) as ctx:
            run_ctc_batch(
                [Recording("r1", (1, 2), 6, classes=3)],
                [Segment("r1", "w0", 0, 2, scores[:2]),
                 Segment("r1", "w1", 4, 6, scores[4:])],
            )
        self.assertIn("coverage_gap", {p.code for p in ctx.exception.problems})

        with self.assertRaises(CtcRoundRejected) as ctx:
            run_ctc_batch(
                [Recording("r1", (1, 2), 6, classes=3)],
                [Segment("r1", "w0", 0, 4, scores[:4]),
                 Segment("r1", "w1", 3, 6, scores[3:])],
            )
        self.assertIn("overlapping_segments", {p.code for p in ctx.exception.problems})

        with self.assertRaises(CtcRoundRejected) as ctx:
            run_ctc_batch(
                [Recording("r1", (1, 2), 6, classes=3)],
                [Segment("ghost", "w0", 0, 6, scores)],
            )
        self.assertIn("unknown_recording", {p.code for p in ctx.exception.problems})

        with self.assertRaises(CtcRoundRejected) as ctx:
            run_ctc_batch(
                [Recording("r1", (1, 2), 6, classes=3)],
                [Segment("r1", "w0", 0, 3, scores[:3]),
                 Segment("r1", "w0", 3, 6, scores[3:])],
            )
        self.assertIn("worker_multiple_segments", {p.code for p in ctx.exception.problems})

    def test_empty_and_infeasible_transcript_rejected(self):
        scores = make_scores(random.Random(3), 2, 3)
        with self.assertRaises(CtcRoundRejected) as ctx:
            run_ctc_batch([Recording("r1", (), 2, classes=3)],
                          [Segment("r1", "w0", 0, 2, scores)])
        self.assertIn("empty_transcript", {p.code for p in ctx.exception.problems})
        # Opt-in allows the degenerate all-blank CTC.
        publication = run_ctc_batch(
            [Recording("r1", (), 2, classes=3)],
            [Segment("r1", "w0", 0, 2, scores)],
            allow_empty_transcript=True,
        )
        self.assertTrue(math.isfinite(publication.loss))

        bad = make_scores(random.Random(4), 2, 3)
        with self.assertRaises(CtcRoundRejected) as ctx:
            run_ctc_batch([Recording("r1", (1, 1, 1), 2, classes=3)],
                          [Segment("r1", "w0", 0, 2, bad)])
        self.assertIn("infeasible_transcript", {p.code for p in ctx.exception.problems})

    def test_malformed_segment_rejected_at_construction(self):
        with self.assertRaises(ValueError):
            Segment("r1", "w0", 0, 3, [[0.1, 0.2], [0.3, 0.4]])  # 2 rows for length 3
        with self.assertRaises(ValueError):
            Segment("r1", "w0", 2, 2, [[0.1, 0.2]])  # empty range

    def test_idempotent_retry_and_conflicting_retry(self):
        round_ = self._round()
        scores = make_scores(random.Random(5), 6, 3)
        segment = Segment("r1", "w0", 0, 6, scores)
        round_.submit(segment)
        round_.submit(segment)  # identical retry is idempotent
        self.assertEqual(len(round_._pending), 1)
        different = Segment("r1", "w0", 0, 6, make_scores(random.Random(6), 6, 3))
        with self.assertRaises(ValueError):
            round_.submit(different)
        self.assertEqual(round_.missing, ())

    def test_submit_requires_registered_recording(self):
        round_ = self._round()
        with self.assertRaises(ValueError):
            round_.submit(Segment("other", "w0", 0, 2, [[0.1, 0.2, 0.3]] * 2))

    def test_arrival_order_does_not_change_publication(self):
        recordings = [
            Recording("a", (1, 2, 3), 9, classes=4),
            Recording("b", (2, 1), 7, classes=4),
        ]
        rng = random.Random(11)
        sa = make_scores(rng, 9, 4)
        sb = make_scores(rng, 7, 4)
        layout = [
            Segment("a", "w0", 0, 4, sa[:4]),
            Segment("a", "w1", 4, 9, sa[4:]),
            Segment("b", "w1", 0, 3, sb[:3]),
            Segment("b", "w2", 3, 7, sb[3:]),
        ]
        ordered = run_ctc_batch(recordings, list(layout))
        shuffled = list(layout)
        rng.shuffle(shuffled)
        reordered = run_ctc_batch(recordings, shuffled)
        self.assertEqual(ordered.loss, reordered.loss)
        for rid in ordered.recordings:
            for frame, row in ordered.recording_gradients[rid].items():
                other = reordered.recording_gradients[rid][frame]
                self.assertEqual(tuple(row), tuple(other))
        self.assertEqual(ordered.trace.payload_floats, reordered.trace.payload_floats)


class TestBatchEqualWeighting(unittest.TestCase):
    def test_equal_recording_weights(self):
        rng = random.Random(31)
        specs = [Recording("r0", (1, 2), 5, classes=3), Recording("r1", (2, 1), 5, classes=3)]
        scores0 = make_scores(rng, 5, 3)
        scores1 = make_scores(rng, 5, 3)
        publication = run_ctc_batch(specs, [
            Segment("r0", "w0", 0, 5, scores0),
            Segment("r1", "w1", 0, 5, scores1),
        ])
        nll0 = ctc_nll(scores0, (1, 2))
        nll1 = ctc_nll(scores1, (2, 1))
        self.assertAlmostEqual(publication.loss, (nll0 + nll1) / 2, places=12)
        g0 = ctc_loss_and_grad(scores0, (1, 2)).gradients
        for t in range(5):
            self.assertAlmostEqual(publication.gradient("w0", "r0", t)[0], g0[t][0] / 2, places=12)


class TestPartitionHelpersAndAliases(unittest.TestCase):
    def test_split_frames_matches_uneven_remainder(self):
        ranges = split_frames(10, 4)
        self.assertEqual([(r.start, r.stop) for r in ranges],
                         [(0, 3), (3, 6), (6, 8), (8, 10)])
        self.assertEqual([r.width for r in ranges], [3, 3, 2, 2])
        self.assertEqual([r.width for r in split_frames(5, 4)], [2, 1, 1, 1])
        with self.assertRaises(ValueError):
            split_frames(3, 5)

    def test_segments_for_recording_builds_keyed_fragments(self):
        rng = random.Random(77)
        scores = make_scores(rng, 9, 4)
        spec = Recording("r", (1, 2, 1), 9, classes=4)
        segments = segments_for_recording(spec, scores, ("w0", "w1", "w2"))
        self.assertEqual([(s.worker, s.start, s.end) for s in segments],
                         [("w0", 0, 3), ("w1", 3, 6), ("w2", 6, 9)])
        publication = run_ctc_batch([spec], segments)
        full = ctc_loss_and_grad(scores, spec.transcript)
        self.assertAlmostEqual(publication.loss, full.loss, places=12)
        self.assertEqual(sorted(publication.for_worker("w2")), [("r", 6), ("r", 7), ("r", 8)])

    def test_alias_modules_and_root_shims(self):
        self.assertIs(distributed_ctc.run_ctc_batch, run_ctc_batch)
        self.assertIs(ctc_distributed.CtcRound, CtcRound)
        import ctc as root_ctc
        import ctc_round as root_ctc_round
        self.assertIs(root_ctc.ctc_loss_and_grad, ctc_loss_and_grad)
        self.assertIs(root_ctc_round.CtcRound, CtcRound)


if __name__ == "__main__":
    unittest.main(verbosity=2)
