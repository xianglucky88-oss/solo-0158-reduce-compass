"""Specification checks for reducecompass.calibration.

Run from the repository root:

    python3 -B -m unittest discover -s tests -v

or directly:

    python3 -B tests/test_calibration.py
"""

import json
import os
import sys
import unittest
from dataclasses import replace
from math import isclose

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from reducecompass import (  # noqa: E402
    CalibrationConfig,
    CalibrationConsistencyError,
    CalibrationEnd,
    CalibrationRecord,
    LabelInterval,
    Link,
    Topology,
    accumulate_summary,
    assign_score_bins,
    centralized_calibration,
    compare_calibration_results,
    federated_calibration,
    fit_curve,
    grade_distribution_check,
    publish_calibration,
    threshold_decisions,
)


def close_rows(actual, expected, abs_tol=1e-12, rel_tol=1e-12):
    if len(actual) != len(expected):
        return False
    for a_row, e_row in zip(actual, expected):
        if len(a_row) != len(e_row) or not all(
            isclose(a, e, abs_tol=abs_tol, rel_tol=rel_tol) for a, e in zip(a_row, e_row)
        ):
            return False
    return True


def make_ends(*, ends=6, folds=3, bins=4, grades=5, seed=12345, per_end=None):
    """Deterministic ends with interval labels and monotone-bin signal."""
    state = seed & 0xFFFFFFFF

    def rnd():
        nonlocal state
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        return state / 4294967296.0

    centers = {4: (0, 1, 2, 4), 3: (0, 1, 2), 2: (0, 1)}
    center = centers.get(bins, tuple(min(grades - 1, round(b * (grades - 1) / max(1, bins - 1)))
                                    for b in range(bins)))
    result = []
    for end in range(ends):
        count = per_end if per_end is not None else 5 + (end % 4)
        records = []
        for j in range(count):
            b = (j * 2 + end) % bins
            drift = 1 if rnd() < 0.2 else (-1 if rnd() < 0.2 else 0)
            grade = min(grades - 1, max(0, center[b] + drift))
            width_roll = rnd()
            half = 0 if width_roll < 0.4 else (1 if width_roll < 0.8 else 2)
            label = LabelInterval(max(0, grade - half), min(grades - 1, grade + half))
            records.append(CalibrationRecord(bin=b, label=label, weight=0.5 + rnd(),
                                             score=float(b) + (rnd() - 0.5) * 0.3))
        result.append(CalibrationEnd(end=end, fold=end % folds, records=tuple(records)))
    return tuple(result)


class TestIntervalDecisions(unittest.TestCase):
    def test_exact_label_scores_every_threshold(self):
        self.assertEqual(threshold_decisions(3, 5),
                         ((1, 1.0), (2, 1.0), (3, 1.0), (4, 0.0)))

    def test_interval_masks_cut_thresholds(self):
        # [1, 2] with grades 0..4: k=1 certainly reached; k=2 cuts the
        # interval and is skipped; k=3,4 certainly missed.
        self.assertEqual(threshold_decisions(LabelInterval(1, 2), 5),
                         ((1, 1.0), (3, 0.0), (4, 0.0)))

    def test_interval_inside_outer_thresholds(self):
        self.assertEqual(threshold_decisions((1, 3), 5), ((1, 1.0), (4, 0.0)))

    def test_full_range_interval_is_uninformative(self):
        self.assertEqual(threshold_decisions(LabelInterval(0, 4), 5), ())

    def test_pair_and_int_accepted(self):
        self.assertEqual(threshold_decisions((2, 2), 4), threshold_decisions(2, 4))

    def test_out_of_range_rejected(self):
        with self.assertRaises(ValueError):
            threshold_decisions(LabelInterval(0, 5), 5)
        with self.assertRaises(ValueError):
            threshold_decisions((0, 3), 3)

    def test_bad_interval_shape_rejected(self):
        with self.assertRaises(ValueError):
            LabelInterval(2, 1)
        with self.assertRaises(TypeError):
            threshold_decisions(["a", 1], 5)


class TestWeightedMaskedStats(unittest.TestCase):
    def test_only_decidable_thresholds_accumulate(self):
        config_grades = 4
        records = [
            CalibrationRecord(bin=0, label=LabelInterval(1, 2), weight=2.0),
            CalibrationRecord(bin=0, label=0, weight=3.0),
        ]
        summary = accumulate_summary(records, bins=1, grades=config_grades)
        # t=0 (k=1): interval [1,2] positive weight 2 + grade-0 negative w3.
        self.assertEqual(summary.mass[0], (5.0, 3.0, 5.0))
        self.assertEqual(summary.positive[0], (2.0, 0.0, 0.0))

    def test_record_weight_scales_votes(self):
        summary = accumulate_summary([CalibrationRecord(bin=0, label=1, weight=0.25)], 1, 2)
        self.assertEqual(summary.mass[0][0], 0.25)
        self.assertEqual(summary.positive[0][0], 0.25)

    def test_bin_out_of_range(self):
        with self.assertRaises(ValueError):
            accumulate_summary([CalibrationRecord(bin=2, label=0)], bins=2, grades=3)

    def test_bad_dimensions(self):
        with self.assertRaises(ValueError):
            accumulate_summary([], bins=0, grades=3)
        with self.assertRaises(ValueError):
            accumulate_summary([], bins=2, grades=1)


class TestPavaObjective(unittest.TestCase):
    def _config(self, **overrides):
        values = dict(bins=3, grades=2, folds=1, prior=0.5, prior_weight=2.0)
        values.update(overrides)
        return CalibrationConfig(**values)

    def test_unpooled_hand_computed_cell_means(self):
        config = self._config()
        records = [
            CalibrationRecord(bin=0, label=0, weight=1.0),
            CalibrationRecord(bin=1, label=1, weight=1.0),
            CalibrationRecord(bin=2, label=1, weight=10.0),
        ]
        curve = fit_curve(accumulate_summary(records, 3, 2), config)
        self.assertTrue(close_rows(curve.threshold_probabilities,
                                  ((1 / 3,), (2 / 3,), (11 / 12,))))
        self.assertEqual(curve.pava_blocks, (3,))
        # Complete grade probabilities derived from the threshold survival curve.
        self.assertTrue(close_rows(
            curve.grade_probabilities,
            ((2 / 3, 1 / 3), (1 / 3, 2 / 3), (1 / 12, 11 / 12)), abs_tol=1e-15))

    def test_violating_anchors_are_pooled_with_prior(self):
        config = self._config(bins=2, prior_weight=1.0)
        records = [
            CalibrationRecord(bin=0, label=1, weight=10.0),       # strong positive
            CalibrationRecord(bin=1, label=LabelInterval(0, 1)),  # no decidable vote
        ]
        curve = fit_curve(accumulate_summary(records, 2, 2), config)
        # Bin0 block quadratic W=10+1=11, N=10+0.5=10.5 (mean 21/22); bin1 has
        # no decidable vote and only its prior cell W=1, N=0.5 (mean 1/2).
        # The decreasing adjacent means are pooled: W=12, N=11 -> 11/12.
        self.assertEqual(curve.pava_blocks, (1,))
        self.assertTrue(close_rows(curve.threshold_probabilities, ((11 / 12,), (11 / 12,))))

    def test_curve_is_monotone_and_bounded_for_many_fixtures(self):
        ends = make_ends()
        config = CalibrationConfig(bins=4, grades=5, folds=3,
                                   prior=(0.1, 0.2, 0.3, 0.25, 0.15),
                                   prior_weight=((1, 2, 1.5, 0.5), (1.5, 1, 2, 1),
                                                 (2, 1.5, 1, 2.5), (0.5, 2.5, 1.5, 1)))
        result = publish_calibration(ends, config)
        for curve in (result.deployment, *result.oof_curves):
            for t in range(config.thresholds):
                column = [curve.threshold_probabilities[b][t] for b in range(config.bins)]
                self.assertTrue(all(column[b] <= column[b + 1] + 1e-12
                                    for b in range(config.bins - 1)), column)
            for row in curve.grade_probabilities:
                self.assertTrue(all(-1e-12 <= g <= 1 + 1e-12 for g in row))
                self.assertAlmostEqual(sum(row), 1.0, places=12)
                self.assertGreaterEqual(min(row), -1e-12)

    def test_prior_forms(self):
        records = [CalibrationRecord(bin=0, label=1, weight=2.0),
                   CalibrationRecord(bin=1, label=0, weight=1.0)]
        summary = accumulate_summary(records, 2, 3)
        # scalar prior
        c1 = fit_curve(summary, CalibrationConfig(2, 3, 1, prior=0.4, prior_weight=0.5))
        self.assertEqual(c1.prior, (0.4, 0.4))
        # threshold vector length G-1
        c2 = fit_curve(summary, CalibrationConfig(2, 3, 1, prior=(0.8, 0.2), prior_weight=0.5))
        self.assertEqual(c2.prior, (0.8, 0.2))
        # grade vector length G -> tail probabilities
        c3 = fit_curve(summary, CalibrationConfig(2, 3, 1, prior=(0.1, 0.3, 0.6),
                                                  prior_weight=0.5))
        self.assertTrue(close_rows([c3.prior], [(0.9, 0.6)]))
        # empirical pooled prior per threshold
        c4 = fit_curve(summary, CalibrationConfig(2, 3, 1, prior=None, prior_weight=1e-6))
        # t=0 votes: bin0 positive w2, bin1 negative w1 -> 2/3; t=1: exact
        # grade-1 and grade-0 records both miss threshold k=2 -> pooled rate 0.
        self.assertTrue(close_rows([c4.prior], [(2 / 3, 0.0)], abs_tol=1e-12))

    def test_prior_weight_shapes(self):
        summary = accumulate_summary([CalibrationRecord(bin=0, label=1)], 2, 3)
        for weight in (1.0, (2.0, 3.0), ((1.0, 2.0), (3.0, 4.0)), (1.0, 2.0, 3.0, 4.0)):
            config = CalibrationConfig(2, 3, 1, prior=0.5, prior_weight=weight)
            curve = fit_curve(summary, config)
            self.assertEqual(len(curve.threshold_probabilities), 2)

    def test_invalid_prior_weights_and_prior(self):
        with self.assertRaises(ValueError):
            CalibrationConfig(2, 3, 1, prior_weight=0.0)
        with self.assertRaises(ValueError):
            CalibrationConfig(2, 3, 1, prior_weight=((1.0, 2.0), (1.0, -0.5)))
        with self.assertRaises(ValueError):
            CalibrationConfig(2, 3, 1, prior_weight=(1.0, 2.0, 3.0))
        summary = accumulate_summary([CalibrationRecord(bin=0, label=1)], 2, 3)
        # Length G grade vector that does not sum to one is rejected at fit.
        with self.assertRaises(ValueError):
            fit_curve(summary, CalibrationConfig(2, 3, 1, prior=(0.1, 0.2, 0.3)))
        # Length T threshold vector with a probability outside [0, 1].
        with self.assertRaises(ValueError):
            fit_curve(summary, CalibrationConfig(2, 3, 1, prior=(1.0, 2.0)))
        # Length matching neither the grade nor threshold count.
        with self.assertRaises(ValueError):
            fit_curve(summary, CalibrationConfig(2, 3, 1, prior=(0.1, 0.2, 0.3, 0.4)))
        # A valid length-T vector is accepted.
        curve = fit_curve(summary, CalibrationConfig(2, 3, 1, prior=(0.8, 0.2)))
        self.assertEqual(curve.prior, (0.8, 0.2))

    def test_bad_config_shape(self):
        with self.assertRaises(ValueError):
            CalibrationConfig(bins=0, grades=3, folds=1)
        with self.assertRaises(ValueError):
            CalibrationConfig(bins=2, grades=1, folds=1)
        with self.assertRaises(ValueError):
            CalibrationConfig(bins=2, grades=3, folds=0)
        with self.assertRaises(ValueError):
            CalibrationConfig(bins=2, grades=3, folds=1, algorithm="magic")


class TestOutOfFoldExclusion(unittest.TestCase):
    def test_one_end_per_fold_matches_direct_leaveout(self):
        ends = tuple(
            CalibrationEnd(end=e, fold=e, records=(
                CalibrationRecord(bin=e % 2, label=e % 3, weight=1.0),
                CalibrationRecord(bin=(e + 1) % 2, label=(e + 1) % 3, weight=0.7),
            ))
            for e in range(4)
        )
        config = CalibrationConfig(bins=2, grades=3, folds=4, prior=0.5, prior_weight=1.0)
        result = publish_calibration(ends, config)
        for record in result.oof_records:
            end = ends[record.end]
            training = [r for other in ends if other.fold != record.fold for r in other.records]
            expected = fit_curve(accumulate_summary(training, 2, 3), config)
            self.assertTrue(close_rows(
                [record.grade_probabilities], [expected.grade_probabilities[record.bin]],
                abs_tol=1e-9, rel_tol=1e-9))
            self.assertTrue(close_rows(
                [record.threshold_probabilities],
                [expected.threshold_probabilities[record.bin]], abs_tol=1e-9))
        self.assertEqual([r.record_id for r in result.oof_records], list(range(8)))

    def test_all_ends_sharing_fold_are_excluded(self):
        ends = make_ends(ends=6, folds=3, bins=3, grades=4, per_end=2)
        config = CalibrationConfig(bins=3, grades=4, folds=3, prior=(0.2, 0.3, 0.3, 0.2),
                                   prior_weight=1.0)
        result = publish_calibration(ends, config)
        # record 0 is on end 0; fold 0 groups ends 0 and 3.
        self.assertEqual(result.oof_records[0].fold, 0)
        training = [r for end in ends if end.fold != 0 for r in end.records]
        expected = fit_curve(accumulate_summary(training, 3, 4), config)
        self.assertTrue(close_rows(
            [result.oof_records[0].grade_probabilities],
            [expected.grade_probabilities[result.oof_records[0].bin]], abs_tol=1e-9))
        # The OOF curve for fold 0 must be the fit on folds 1 and 2 only.
        self.assertTrue(close_rows(
            result.oof_curves[0].threshold_probabilities,
            expected.threshold_probabilities, abs_tol=1e-9))

    def test_deployment_uses_full_batch(self):
        ends = make_ends(ends=4, folds=2, bins=3, grades=4, per_end=3)
        config = CalibrationConfig(bins=3, grades=4, folds=2, prior=0.6, prior_weight=0.8)
        result = publish_calibration(ends, config)
        full = fit_curve(accumulate_summary([r for e in ends for r in e.records], 3, 4), config)
        self.assertTrue(close_rows(result.deployment.threshold_probabilities,
                                   full.threshold_probabilities, abs_tol=1e-9))


class TestFederatedCentralizedAgreement(unittest.TestCase):
    def setUp(self):
        self.ends = make_ends()
        self.config = CalibrationConfig(
            bins=4, grades=5, folds=3, prior=(0.1, 0.2, 0.3, 0.25, 0.15),
            prior_weight=((1, 2, 1.5, 0.5), (1.5, 1, 2, 1), (2, 1.5, 1, 2.5),
                          (0.5, 2.5, 1.5, 1)),
            atol=1e-10, rtol=1e-10)

    def test_ring_publish_agrees_and_publishes_both_outputs(self):
        result = publish_calibration(self.ends, self.config)
        self.assertIsNotNone(result.consistency)
        self.assertTrue(result.consistency.within_tolerance, result.consistency)
        self.assertLess(result.consistency.max_absolute_error, 1e-8)
        self.assertEqual(len(result.oof_records), result.record_count)
        self.assertEqual(len(result.oof_curves), self.config.folds)
        payload = result.to_dict()
        json.dumps(payload, allow_nan=False)  # must be JSON serializable and finite

    def test_tree_agrees_with_centralized(self):
        config = replace(self.config, algorithm="tree")
        result = publish_calibration(self.ends, config)
        self.assertTrue(result.consistency.within_tolerance, result.consistency)

    def test_doubling_requires_power_of_two_and_works_then(self):
        with self.assertRaises(ValueError):
            federated_calibration(self.ends, replace(self.config, algorithm="doubling"))
        small = tuple(CalibrationEnd(end=e, fold=e, records=(
            CalibrationRecord(bin=e % 2, label=e % 3),
            CalibrationRecord(bin=(e + 1) % 2, label=(e + 1) % 3, weight=0.5),
        )) for e in range(4))
        config = CalibrationConfig(bins=2, grades=3, folds=4, prior=0.5, prior_weight=1.0,
                                   algorithm="doubling")
        result = publish_calibration(small, config)
        self.assertTrue(result.consistency.within_tolerance, result.consistency)

    def test_federated_matches_centralized_directly(self):
        fed = federated_calibration(self.ends, self.config)
        cen = centralized_calibration(self.ends, self.config)
        report = compare_calibration_results(fed, cen)
        self.assertTrue(report.within_tolerance, report)
        self.assertGreater(report.compared_values, 0)

    def test_consistency_gate_detects_divergence(self):
        fed = federated_calibration(self.ends, self.config)
        cen = centralized_calibration(self.ends, self.config)
        tampered_deployment = replace(
            cen.deployment,
            threshold_probabilities=tuple(
                tuple(1.0 - value for value in row) for row in cen.deployment.threshold_probabilities),
        )
        tampered = replace(cen, deployment=tampered_deployment)
        report = compare_calibration_results(fed, tampered)
        self.assertFalse(report.within_tolerance)
        self.assertGreater(report.max_absolute_error, 0.5)
        self.assertTrue(issubclass(CalibrationConsistencyError, ValueError))


class TestCommunicationComplexity(unittest.TestCase):
    def test_traffic_constant_when_records_grow(self):
        ends = make_ends(ends=6, folds=3, bins=4, grades=5, per_end=4)
        config = CalibrationConfig(bins=4, grades=5, folds=3, prior=0.5, prior_weight=1.0)
        first = federated_calibration(ends, config)
        widths = [first.communication.payload_width]
        bytes_seen = [first.communication.bytes_on_links]
        for factor in (5, 50):
            grown = tuple(CalibrationEnd(end=e.end, fold=e.fold, records=e.records * factor)
                          for e in ends)
            grown_result = federated_calibration(grown, config)
            widths.append(grown_result.communication.payload_width)
            bytes_seen.append(grown_result.communication.bytes_on_links)
            self.assertEqual(grown_result.record_count, first.record_count * factor)
        expected_width = 2 * 3 * 4 * 4
        self.assertEqual(widths, [expected_width] * 3)
        self.assertEqual(bytes_seen, [bytes_seen[0]] * 3)
        self.assertGreater(bytes_seen[0], 0)
        self.assertEqual(first.communication.collective_max_error, 0.0)

    def test_payload_width_grows_only_with_shape(self):
        config = CalibrationConfig(bins=5, grades=6, folds=4)
        self.assertEqual(config.payload_width, 2 * 4 * 5 * 5)

    def test_topology_rank_mismatch_rejected(self):
        ends = make_ends(ends=4, folds=2, bins=2, grades=3, per_end=1)
        config = CalibrationConfig(bins=2, grades=3, folds=2)
        with self.assertRaises(ValueError):
            federated_calibration(ends, config, Topology.mesh(3))

    def test_disconnected_topology_is_locatable_failure(self):
        ends = make_ends(ends=4, folds=2, bins=2, grades=3, per_end=1)
        config = CalibrationConfig(bins=2, grades=3, folds=2)
        topology = Topology(4, (
            Link(0, 1, 8, 1), Link(1, 0, 8, 1),
            Link(1, 2, 8, 1), Link(2, 1, 8, 1),
        ))
        with self.assertRaises(ValueError):
            federated_calibration(ends, config, topology)


class TestInputValidation(unittest.TestCase):
    def config(self, **kw):
        values = dict(bins=2, grades=3, folds=2)
        values.update(kw)
        return CalibrationConfig(**values)

    def test_empty_and_duplicate_and_noncontiguous_ends(self):
        config = self.config()
        with self.assertRaises(ValueError):
            publish_calibration((), config)
        ends = make_ends(ends=2, folds=2, bins=2, grades=3, per_end=1)
        duplicate = (ends[0], CalibrationEnd(end=0, fold=0, records=ends[0].records))
        with self.assertRaises(ValueError):
            publish_calibration(duplicate, config)
        gap = (CalibrationEnd(end=0, fold=0, records=ends[0].records),
               CalibrationEnd(end=2, fold=1, records=ends[1].records))
        with self.assertRaises(ValueError):
            publish_calibration(gap, config)

    def test_fold_id_out_of_range(self):
        ends = (CalibrationEnd(end=0, fold=5, records=(CalibrationRecord(0, 0),)),)
        with self.assertRaises(ValueError):
            publish_calibration(ends, self.config(folds=2))

    def test_end_without_records_rejected(self):
        ends = (CalibrationEnd(end=0, fold=0, records=()),)
        with self.assertRaises(ValueError):
            publish_calibration(ends, self.config(folds=1))

    def test_record_weight_must_be_nonnegative(self):
        with self.assertRaises(ValueError):
            CalibrationRecord(bin=0, label=0, weight=-1.0)


class TestScoreBinningAndShim(unittest.TestCase):
    def test_assign_score_bins_conventions(self):
        edges = (0.5, 1.5, 2.5)
        scores = (-1.0, 0.49, 0.5, 1.49, 1.5, 2.49, 2.5, 5.0)
        self.assertEqual(assign_score_bins(scores, edges), (0, 0, 1, 1, 2, 2, 3, 3))

    def test_assign_score_bins_validation(self):
        with self.assertRaises(ValueError):
            assign_score_bins([1.0], ())
        with self.assertRaises(ValueError):
            assign_score_bins([1.0], (1.0, 1.0))
        with self.assertRaises(ValueError):
            assign_score_bins([float("nan")], (1.0,))

    def test_grade_distribution_check_on_fixture(self):
        ends = make_ends()
        config = CalibrationConfig(bins=4, grades=5, folds=3, prior=(0.1, 0.2, 0.3, 0.25, 0.15),
                                   prior_weight=1.5)
        result = publish_calibration(ends, config)
        for curve in (result.deployment, *result.oof_curves):
            report = grade_distribution_check(curve)
            self.assertTrue(report["valid"], report)

    def test_top_level_shim_exports_api(self):
        import calibration as top_level_calibration

        self.assertIs(top_level_calibration.publish_calibration, publish_calibration)
        self.assertIs(top_level_calibration.CalibrationConfig, CalibrationConfig)


class TestShippedExampleWorkflow(unittest.TestCase):
    def test_example_calibration_workflow_passes(self):
        import example  # noqa: F401  (repository root is on sys.path)

        outcome = example.calibration()
        checks = outcome["checks"]
        for key, value in checks.items():
            if isinstance(value, bool):
                self.assertTrue(value, msg=f"{key} failed: {checks}")
        self.assertTrue(outcome["consistency"]["within_tolerance"])
        self.assertEqual(checks["traffic_bytes_n_vs_20n"][0],
                         checks["traffic_bytes_n_vs_20n"][1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
