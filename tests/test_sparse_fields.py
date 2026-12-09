"""Behavioral checks for field-sparse multi-task reduction.

Runs under pytest (plain ``test_*`` functions) and directly with
``python3 -B tests/test_sparse_fields.py`` (std-lib only).
"""
import math
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE))

from reducecompass import (  # noqa: E402
    Field, FieldContribution, FieldPart, FieldReport, Result, RoundResult, Link, Rounds,
    Schema, Topology, field_contribution, hot_links, reduce_fields,
    reduce_sparse, sparse_contribution, partial_contribution,
)
import example  # noqa: E402


SCHEMA = Schema((Field('task_a', 2), Field('task_b', 1), Field('quiet', 1)))


def make_items(revision=7):
    return [
        field_contribution(SCHEMA, 0, revision, 2, {'task_a': [1.0, 2.0]}),
        field_contribution(SCHEMA, 1, revision, 4, {'task_a': [3.0, 4.0],
                                                    'task_b': FieldPart([5.0], 2)}),
        field_contribution(SCHEMA, 2, revision, 1, {'task_b': FieldPart([-5.0], 2)}),
        field_contribution(SCHEMA, 3, revision, 0, {}),
    ]


def expect_value_error(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError('expected ValueError')


def test_public_api_surface():
    assert FieldPart and FieldReport and RoundResult and FieldContribution
    assert sparse_contribution is field_contribution
    assert partial_contribution is field_contribution
    assert reduce_sparse is reduce_fields


def test_per_field_weighted_means_and_counts():
    result = reduce_fields(make_items(), Topology.mesh(4), 7)
    a = result.fields['task_a']
    b = result.fields['task_b']
    quiet = result.fields['quiet']
    assert isinstance(a, FieldReport)
    assert (a.name, a.width, a.examples) == ('task_a', 2, 6)
    assert math.isclose(a.values[0], 14 / 6, rel_tol=0, abs_tol=1e-12)
    assert math.isclose(a.values[1], 20 / 6, rel_tol=0, abs_tol=1e-12)
    assert a.contributors == (0, 1)
    # Different per-field denominator: task_b uses 2+2 samples, not rank totals.
    assert b.examples == 4 and b.values == (0.0,) and b.status == 'contributed'
    assert b.contributors == (1, 2)
    # Never-contributed field is None / absent, not a zero gradient.
    assert quiet.status == 'absent' and quiet.values is None
    assert quiet.examples == 0 and quiet.contributors == ()
    assert quiet.mean is None and quiet.samples == 0 and quiet.absent
    assert b.mean == (0.0,) and b.samples == 4 and b.contributed


def test_exact_zero_single_contributor_is_still_contributed():
    schema = Schema((Field('zero', 2), Field('missing', 1)))
    items = [
        field_contribution(schema, 0, 0, 3, {'zero': [0.0, -0.0]}),
        field_contribution(schema, 1, 0, 1, {}),
    ]
    result = reduce_fields(items, Topology.mesh(2), 0)
    zero = result.fields['zero']
    missing = result.fields['missing']
    assert zero.contributed and zero.examples == 3
    assert zero.values == (0.0, 0.0)  # signed zero normalized for observability
    assert missing.absent and missing.values is None


def test_all_ranks_see_identical_round_result_including_forwarder():
    result = reduce_fields(make_items(), Topology.mesh(4), 7)
    assert len(result.rank_outputs) == 4
    for rank in range(4):
        assert result.rank_outputs[rank] == result.reports
        view = result.tensors(rank)
        assert set(view) == {'task_a', 'task_b', 'quiet'}
        assert view['quiet'] is None
        assert view['task_b'] == (0.0,)
        assert math.isclose(view['task_a'][0], 14 / 6, abs_tol=1e-12)
    # The empty-part rank 3 still appears as a sender in the communication trace.
    senders = {transit.sender for phase in result.trace.phases for transit in phase.transits}
    assert 3 in senders


def test_sparse_trace_counts_actual_transmission():
    result = reduce_fields(make_items(), Topology.mesh(4), 7)
    counts = [t.byte_count for p in result.trace.phases for t in p.transits]
    # width-1 chunks: absent slot -> header only (16); present -> 16 + 8.
    assert set(counts) <= {16, 24}
    assert counts.count(16) == 6
    assert result.trace.bytes_on_links == sum(counts) == 528
    assert hot_links(result.trace)  # reusable trace aggregation
    assert sum(bytes_on_edge for _, bytes_on_edge in hot_links(result.trace)) == \
        result.trace.bytes_on_links
    # Strictly less traffic than sending every field placeholder on every message.
    dense_schema = SCHEMA
    dense_items = [
        example.contribution(dense_schema, r, 7, 1,
                             {'task_a': [float(r), float(r)], 'task_b': [float(r)],
                              'quiet': [float(r)]})
        for r in range(4)
    ]
    dense = example.reduce(dense_items, Topology.mesh(4), 7)
    assert result.trace.bytes_on_links < dense.trace.bytes_on_links == 576


def test_empty_round_is_visible_and_header_only():
    schema = Schema((Field('head', 1), Field('tail', 2)))
    items = [field_contribution(schema, r, 3, 0, {}) for r in range(3)]
    result = reduce_fields(items, Topology.mesh(3), 3, algorithm='tree')
    assert result.empty is True and result.updated is False
    assert result.agreement.within_tolerance
    assert all(r.absent and r.values is None and r.examples == 0 for r in result.reports)
    assert len(result.trace.phases) == 4
    counts = [t.byte_count for p in result.trace.phases for t in p.transits]
    assert counts == [16] * 4 and result.trace.bytes_on_links == 64

    # Ring and doubling also accept an all-empty round.
    ring = reduce_fields(items, Topology.mesh(3), 3, algorithm='ring')
    assert ring.empty and ring.trace.bytes_on_links == 16 * 12  # 4 phases x 3 messages
    empty4 = [field_contribution(schema, r, 3, 0, {}) for r in range(4)]
    doubling = reduce_fields(empty4, Topology.mesh(4), 3, algorithm='doubling')
    assert doubling.empty and all(t.byte_count == 16 for p in doubling.trace.phases
                                  for t in p.transits)
    assert doubling.trace.bytes_on_links == 128


def test_algorithms_agree_on_sparse_means():
    items = make_items()
    ring = reduce_fields(items, Topology.mesh(4), 7, algorithm='ring')
    doubling = reduce_fields(items, Topology.mesh(4), 7, algorithm='doubling')
    tree = reduce_fields(items, Topology.mesh(4), 7, algorithm='tree')
    for other in (doubling, tree):
        assert other.agreement.within_tolerance
        for name in ('task_a', 'task_b'):
            left = ring.fields[name].values
            right = other.fields[name].values
            assert all(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
                       for a, b in zip(left, right))
        assert other.fields['quiet'].values is None
    # Non-power-of-two doubling remains structurally rejected.
    expect_value_error(reduce_fields,
                       [field_contribution(SCHEMA, r, 1, 0, {}) for r in range(3)],
                       Topology.mesh(3), 1, algorithm='doubling')


def test_disconnected_topology_is_locatable_rejection():
    topology = Topology(3, (Link(0, 1, 8, 1), Link(1, 0, 8, 1)))
    items = [field_contribution(SCHEMA, r, 1, 0, {}) for r in range(3)]
    try:
        reduce_fields(items, topology, 1)
    except ValueError as error:
        assert 'unreachable' in str(error).lower() or 'unreachable' in type(error).__name__.lower()
    else:
        raise AssertionError('disconnected sparse round was accepted')


def test_rounds_accept_sparse_and_publish_empty():
    rounds = Rounds(Topology.mesh(4), SCHEMA, revision=7)
    items = make_items(7)
    for item in items:
        rounds.submit(item)
        rounds.submit(item)  # identical retry is idempotent
    published = rounds.publish()
    assert rounds.revision == 8 and rounds.latest is published
    assert isinstance(published, RoundResult) and published.empty is False
    assert published.fields['quiet'].values is None
    # A second, entirely empty revision is still published and visible.
    empty = [field_contribution(SCHEMA, r, 8, 0, {}) for r in range(4)]
    rounds2 = Rounds(Topology.mesh(4), SCHEMA, revision=8)
    for item in empty:
        rounds2.submit(item)
    empty_published = rounds2.publish()
    assert rounds2.revision == 9 and rounds2.latest is empty_published and empty_published.empty


def test_rounds_conflict_and_missing_rank_still_enforced():
    rounds = Rounds(Topology.mesh(4), SCHEMA, revision=0)
    rounds.submit(make_items(0)[0])
    conflicting = field_contribution(SCHEMA, 0, 0, 2, {'task_a': [9.0, 9.0]})
    try:
        rounds.submit(conflicting)
    except ValueError:
        assert rounds.missing == (1, 2, 3)
    else:
        raise AssertionError('conflicting sparse contribution replaced first submission')
    try:
        rounds.publish()
    except ValueError:
        pass
    else:
        raise AssertionError('incomplete sparse round published')


def test_mixed_dense_and_sparse_inputs_normalize():
    schema = Schema((Field('a', 1), Field('b', 1)))
    topology = Topology.mesh(2)
    dense0 = example.contribution(schema, 0, 0, 1, {'a': [1.0], 'b': [10.0]})
    sparse1 = field_contribution(schema, 1, 0, 1, {'a': [3.0]})  # b absent on rank 1
    result = reduce_fields([dense0, sparse1], topology, 0)
    assert result.fields['a'].examples == 2
    assert math.isclose(result.fields['a'].values[0], 2.0)  # (1*1 + 3*1)/2
    assert result.fields['b'].examples == 1 and result.fields['b'].values == (10.0,)
    assert result.fields['b'].contributors == (0,)


def test_multihop_line_topology_conserves_link_usage():
    schema = Schema((Field('a', 1), Field('b', 1)))
    topology = Topology(3, tuple(Link(i, j, 8, 2)
                                 for i, j in ((0, 1), (1, 0), (1, 2), (2, 1))))
    items = [
        field_contribution(schema, 0, 0, 1, {'a': [1.0]}),
        field_contribution(schema, 1, 0, 1, {'a': [2.0], 'b': [3.0]}),
        field_contribution(schema, 2, 0, 1, {}),
    ]
    result = reduce_fields(items, topology, 0)
    assert result.fields['a'].values == (1.5,)
    assert result.fields['b'].values == (3.0,)
    assert sum(bytes_on_edge for _, bytes_on_edge in hot_links(result.trace)) \
        == result.trace.bytes_on_links
    assert any(len(transit.edges) > 1 for phase in result.trace.phases
               for transit in phase.transits)
    assert all(transit.byte_count in (16, 24) for phase in result.trace.phases
               for transit in phase.transits)


def test_zero_sample_submission_is_contributed_zero_weight():
    schema = Schema((Field('z', 1), Field('absent', 1)))
    items = [
        FieldContribution(schema, 0, 0, {'z': FieldPart([7.0], 0)}),
        FieldContribution(schema, 1, 0, {}),
    ]
    result = reduce_fields(items, Topology.mesh(2), 0)
    z = result.fields['z']
    assert z.contributed and z.examples == 0 and z.values == (0.0,) and z.contributors == (0,)
    assert result.fields['absent'].absent and result.fields['absent'].values is None
    assert result.agreement.within_tolerance


def test_input_validation():
    good = make_items(0)
    expect_value_error(field_contribution, SCHEMA, 0, 0, 1, {'nope': [1.0]})
    expect_value_error(field_contribution, SCHEMA, 0, 0, 1, {'task_a': [1.0]})  # width 2
    expect_value_error(FieldPart, [1.0], -1)
    expect_value_error(FieldPart, [float('nan')], 1)
    expect_value_error(FieldContribution, SCHEMA, 0, 0, {'task_a': FieldPart([1.0], 1)})  # width
    expect_value_error(reduce_fields, good[:3], Topology.mesh(4), 0)  # only 3 ranks
    wrong_revision = [field_contribution(SCHEMA, r, 5, 0, {}) for r in range(4)]
    expect_value_error(reduce_fields, wrong_revision, Topology.mesh(4), 0)


def test_reduce_entry_dispatches_sparse_inputs():
    from reducecompass import reduce as dense_reduce
    result = dense_reduce(make_items(), Topology.mesh(4), 7)
    assert isinstance(result, RoundResult)
    assert result.fields['quiet'].values is None
    assert result.fields['task_b'].values == (0.0,)
    # Dense Contribution inputs still return the classic Result type.
    dense_items = [
        example.contribution(SCHEMA, r, 7, 1,
                             {'task_a': [float(r), float(r)], 'task_b': [float(r)],
                              'quiet': [float(r)]})
        for r in range(4)
    ]
    classic = dense_reduce(dense_items, Topology.mesh(4), 7)
    assert isinstance(classic, Result)
    assert classic.examples == 4
    # quiet values 0,1,2,3 with equal samples -> weighted mean 1.5
    assert math.isclose(classic.tensors(0)['quiet'][0], 1.5, abs_tol=1e-12)
    assert all(view == classic.rank_outputs[0] for view in classic.rank_outputs)


def test_existing_workflows_still_pass():
    for name, work in example.WORKFLOWS.items():
        work()  # each workflow carries its own assertions


def _run_all():
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith('test_') and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
        except Exception as error:  # noqa: BLE001
            failed += 1
            print(f'FAIL {name}: {type(error).__name__}: {error}')
        else:
            print(f'PASS {name}')
    print(f'{len(tests) - failed}/{len(tests)} checks passed')
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(_run_all())
