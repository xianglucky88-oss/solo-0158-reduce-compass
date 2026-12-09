"""Collective communication variants on deterministic local inputs."""
from dataclasses import replace
from math import isclose
import json
import sys

from reducecompass import (CalibrationConfig, CalibrationEnd, CalibrationRecord, LabelInterval,
                           accumulate_summary, assign_score_bins, federated_calibration, fit_curve,
                           publish_calibration, threshold_decisions, Field, Link, Rounds, Schema,
                           Topology, compare_workloads, contribution, hot_links, plan_for,
                           rank_plans, reduce, simulate, split_chunks)


def fixture(ranks=4, width=5, revision=4):
    schema = Schema((Field('bias', 1), Field('matrix', width - 1)))
    items = [contribution(schema, r, revision, r, {'matrix': [r + j for j in range(width - 1)], 'bias': [r]})
             for r in range(ranks)]
    return schema, items


def weighted():
    _, items = fixture()
    result = reduce(reversed(items), Topology.mesh(4), 4)
    expected = 14 / 6
    assert result.examples == 6 and result.agreement.within_tolerance
    assert isclose(result.tensors(0)['bias'][0], expected)
    assert all(result.rank_outputs[0] == rank for rank in result.rank_outputs)
    return result.tensors(0)


def uneven_chunks():
    sizes = [c.width for c in split_chunks(5, 4)]
    assert sizes == [2, 1, 1, 1]
    schema = Schema((Field('scalar', 1),))
    items = [contribution(schema, r, 0, 1, {'scalar': [r]}) for r in range(4)]
    result = reduce(items, Topology.mesh(4), 0)
    assert result.rank_outputs == ((1.5,),) * 4
    return result.trace.bytes_on_links


def doubling():
    _, items = fixture()
    topology = Topology.mesh(4)
    a = reduce(items, topology, 4, algorithm='doubling')
    b = reduce(items, topology, 4, algorithm='ring')
    assert len(a.trace.phases) == 2 and len(b.trace.phases) == 6
    assert a.agreement.within_tolerance and b.agreement.within_tolerance
    return [a.trace.ticks, b.trace.ticks]


def non_power_tree():
    _, items = fixture(ranks=3)
    topology = Topology.mesh(3)
    result = reduce(items, topology, 4, algorithm='tree')
    assert result.agreement.within_tolerance and len(result.trace.phases) == 4
    try:
        plan_for('doubling', 3, 5)
    except ValueError:
        return result.rank_outputs[0]
    raise AssertionError('non-power-of-two doubling accepted')


def disconnected():
    _, items = fixture(ranks=3)
    topology = Topology(3, (Link(0, 1, 8, 1), Link(1, 0, 8, 1)))
    assert rank_plans(topology, 5) == ()
    try:
        reduce(items, topology, 4, algorithm='ring')
    except ValueError as error:
        return str(error)
    raise AssertionError('disconnected network accepted')


def routed_trace():
    topology = Topology(3, tuple(Link(i, j, 8, 2) for i, j in ((0, 1), (1, 0), (1, 2), (2, 1))))
    trace = simulate(plan_for('ring', 3, 11), topology)
    assert any(len(t.edges) == 2 for p in trace.phases for t in p.transits)
    assert sum(byte_count for _, byte_count in hot_links(trace)) == trace.bytes_on_links
    return [trace.ticks, hot_links(trace)]


def load_plan():
    topo = Topology.mesh(8, latency=10, bytes_per_tick=32)
    rows = compare_workloads(topo, (5, 4096))
    assert rows[0].fastest == 'doubling' and rows[1].fastest == 'ring'
    return [(r.width, r.fastest, r.ticks) for r in rows]


def round_publication():
    schema, items = fixture()
    rounds = Rounds(Topology.mesh(4), schema, revision=4)
    for item in reversed(items[1:]):
        rounds.submit(item)
    try:
        rounds.publish()
    except ValueError:
        assert rounds.missing == (0,) and rounds.latest is None
    else:
        raise AssertionError('incomplete revision was published')
    rounds.submit(items[0])
    rounds.submit(items[0])
    result = rounds.publish()
    assert rounds.revision == 5 and result.revision == 4 and rounds.latest is result
    return rounds.revision


def conflicting_retry():
    schema, items = fixture()
    rounds = Rounds(Topology.mesh(4), schema, revision=4)
    rounds.submit(items[0])
    conflicting = contribution(schema, 0, 4, 1, {'bias': [9], 'matrix': [0] * 4})
    try:
        rounds.submit(conflicting)
    except ValueError:
        assert rounds.missing == (1, 2, 3)
        return rounds.missing
    raise AssertionError('conflicting gradient replaced a contribution')


def rounding_agreement():
    schema = Schema((Field('grad', 1),))
    values = [4e18, 4, -4e18, 4]
    items = [contribution(schema, r, 0, 1, {'grad': [value]}) for r, value in enumerate(values)]
    rounds = Rounds(Topology.mesh(4), schema)
    for item in items:
        rounds.submit(item)
    try:
        rounds.publish(algorithm='doubling', atol=0, rtol=0)
    except ArithmeticError:
        assert rounds.revision == 0 and rounds.latest is None and rounds.missing == ()
    else:
        raise AssertionError('a numerically divergent round was published')
    result = rounds.publish(algorithm='tree', atol=2, rtol=0)
    assert result.agreement.within_tolerance
    return result.agreement.max_absolute_error


# ---------------------------------------------------------------------------
# Interval-label grade calibration: monotone threshold curves, end-group OOF,
# and fixed-width federated summaries whose traffic is independent of N.
# ---------------------------------------------------------------------------

CAL_BINS = 4
CAL_GRADES = 5
CAL_FOLDS = 3
CAL_ENDS = 6
# Score cuts on the grade scale: four ordered bins aligned with grades 0..4.
CAL_SCORE_EDGES = (0.5, 1.5, 2.5)


class _DeterministicRandom:
    """Tiny deterministic LCG so the demo output is stable across runs."""

    def __init__(self, seed):
        self.state = seed & 0xFFFFFFFF

    def random(self):
        self.state = (1664525 * self.state + 1013904223) & 0xFFFFFFFF
        return self.state / 4294967296.0


def calibration_ends(repeat=1):
    """Six ends in three folds (two ends per fold) with interval review labels.

    Raw scores are generated around a latent grade and then assigned to the
    fixed score bins through ``CAL_SCORE_EDGES``; labels are exact grades or
    grade intervals around the same latent grade.
    """
    rng = _DeterministicRandom(20261209)
    ends = []
    for end in range(CAL_ENDS):
        records = []
        count = 6 + (end * 2 + 1) % 5  # 6..10 records per end
        raw_scores = []
        latent_grades = []
        for j in range(count):
            base_grade = (j + end * 2) % CAL_GRADES
            drift_roll = rng.random()
            drift = 1 if drift_roll < 0.22 else (-1 if rng.random() < 0.22 else 0)
            grade = min(CAL_GRADES - 1, max(0, base_grade + drift))
            latent_grades.append(grade)
            raw_scores.append(grade + (rng.random() - 0.5) * 0.7)
        bins = assign_score_bins(raw_scores, CAL_SCORE_EDGES)
        for j, (score, grade, bin_index) in enumerate(zip(raw_scores, latent_grades, bins)):
            width_roll = rng.random()
            half_width = 0 if width_roll < 0.42 else (1 if width_roll < 0.8 else 2)
            low = max(0, grade - half_width)
            high = min(CAL_GRADES - 1, grade + half_width)
            weight = 0.5 + rng.random()
            records.append(CalibrationRecord(
                bin=bin_index, label=LabelInterval(low, high), weight=weight, score=score))
        if repeat != 1:
            records = records * repeat
        ends.append(CalibrationEnd(end=end, fold=end % CAL_FOLDS, records=tuple(records)))
    return tuple(ends)


def _assert_curve_shape(curve):
    for t in range(curve.grades - 1):
        column = [curve.threshold_probabilities[b][t] for b in range(curve.bins)]
        assert all(column[b] <= column[b + 1] + 1e-12 for b in range(curve.bins - 1)), column
    for row in curve.grade_probabilities:
        assert all(-1e-12 <= probability <= 1.0 + 1e-12 for probability in row), row
        assert abs(sum(row) - 1.0) < 1e-12, row
        assert min(row) >= -1e-12, row


def calibration():
    ends = calibration_ends()
    config = CalibrationConfig(
        bins=CAL_BINS,
        grades=CAL_GRADES,
        folds=CAL_FOLDS,
        prior=(0.10, 0.20, 0.30, 0.25, 0.15),  # grade prior -> threshold tails
        prior_weight=((1.0, 2.0, 1.5, 0.5),
                      (1.5, 1.0, 2.0, 1.0),
                      (2.0, 1.5, 1.0, 2.5),
                      (0.5, 2.5, 1.5, 1.0)),
        algorithm='ring',
        atol=1e-10,
        rtol=1e-10,
    )
    publication = publish_calibration(ends, config)
    assert publication.consistency is not None
    assert publication.consistency.within_tolerance, publication.consistency
    max_error = publication.consistency.max_absolute_error
    assert max_error < 1e-8, max_error

    _assert_curve_shape(publication.deployment)
    for curve in publication.oof_curves:
        _assert_curve_shape(curve)

    # Interval [1, 2] with five grades decides threshold 1 (certain reach) and
    # thresholds 3, 4 (certain miss); threshold 2 cuts the interval and is skipped.
    assert threshold_decisions(LabelInterval(1, 2), CAL_GRADES) == (
        (1, 1.0), (3, 0.0), (4, 0.0))

    # Record 0 lives on end 0 in fold 0; fold 0 contains ends 0 and 3, so the
    # OOF fit must exclude both. Rebuild that fit directly from the retained ends.
    first = publication.oof_records[0]
    assert (first.record_id, first.end, first.fold) == (0, 0, 0)
    training_records = [record for end in ends if end.fold != 0 for record in end.records]
    expected_oof_curve = fit_curve(accumulate_summary(training_records, CAL_BINS, CAL_GRADES), config)
    expected_grades = expected_oof_curve.grade_probabilities[first.bin]
    assert all(isclose(a, b, abs_tol=1e-9, rel_tol=1e-9)
               for a, b in zip(first.grade_probabilities, expected_grades))

    # Growing every end's record count 20x changes values but not the fixed-width
    # payload or the simulated link traffic.
    big_ends = tuple(CalibrationEnd(end=end.end, fold=end.fold, records=end.records * 20)
                     for end in ends)
    big = federated_calibration(big_ends, config)
    comm = publication.communication
    big_comm = big.communication
    expected_width = 2 * CAL_FOLDS * CAL_BINS * (CAL_GRADES - 1)
    assert comm.payload_width == expected_width == 96
    assert big_comm.payload_width == comm.payload_width
    assert big_comm.phases == comm.phases
    assert big_comm.bytes_on_links == comm.bytes_on_links
    assert big.record_count == publication.record_count * 20

    # Tree reduction (any end count) and ring produce the same fitted curve.
    tree_config = replace(config, algorithm='tree')
    tree_publication = publish_calibration(ends, tree_config)
    assert tree_publication.consistency.within_tolerance
    for b in range(CAL_BINS):
        for t in range(CAL_GRADES - 1):
            assert isclose(tree_publication.deployment.threshold_probabilities[b][t],
                           publication.deployment.threshold_probabilities[b][t],
                           abs_tol=1e-10, rel_tol=1e-10)

    # Recursive doubling structurally requires a power-of-two end count.
    doubling_rejected = False
    try:
        publish_calibration(ends, replace(config, algorithm='doubling'))
    except ValueError:
        doubling_rejected = True
    assert doubling_rejected

    # With four ends (power of two) the doubling path also agrees centrally.
    small_ends = tuple(
        CalibrationEnd(end=e, fold=e, records=(
            CalibrationRecord(bin=e % 3, label=LabelInterval(e % 4, min(3, e + 1)), weight=1.0),
            CalibrationRecord(bin=(e + 1) % 3, label=e % 4, weight=0.5),
        ))
        for e in range(4))
    small_config = CalibrationConfig(bins=3, grades=4, folds=4, prior=0.6, prior_weight=1.5,
                                     algorithm='doubling', atol=1e-10, rtol=1e-10)
    small_publication = publish_calibration(small_ends, small_config)
    assert small_publication.consistency.within_tolerance
    _assert_curve_shape(small_publication.deployment)

    return {
        **publication.to_dict(),
        "checks": {
            "federated_matches_centralized": publication.consistency.within_tolerance,
            "max_absolute_error": max_error,
            "monotone_cross_bin_and_complete_grades": True,
            "interval_masking": True,
            "oof_excludes_every_same_fold_end": True,
            "traffic_bytes_n_vs_20n": [comm.bytes_on_links, big_comm.bytes_on_links],
            "traffic_independent_of_record_count": True,
            "tree_matches_ring": tree_publication.consistency.within_tolerance,
            "doubling_rejected_for_six_ends": doubling_rejected,
            "doubling_agrees_for_four_ends": small_publication.consistency.within_tolerance,
            "base_records": publication.record_count,
            "twenty_x_records": big.record_count,
        },
    }


WORKFLOWS = {work.__name__: work for work in (weighted, uneven_chunks, doubling, non_power_tree,
    disconnected, routed_trace, load_plan, round_publication, conflicting_retry, rounding_agreement,
    calibration)}

if __name__ == '__main__':
    selected = sys.argv[1:] or WORKFLOWS
    print(json.dumps({name: WORKFLOWS[name]() for name in selected}, allow_nan=False))
