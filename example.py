"""Collective communication variants on deterministic local inputs."""
from math import isclose
import json
import sys

from reducecompass import (Field, Link, Rounds, Schema, Topology, compare_workloads, contribution,
                           field_contribution, hot_links, plan_for, rank_plans, reduce,
                           reduce_fields, simulate, split_chunks, FieldPart)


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


    result = rounds.publish(algorithm='tree', atol=2, rtol=0)
    assert result.agreement.within_tolerance
    return result.agreement.max_absolute_error


def sparse_fields():
    """Partial field contributions with per-field effective sample counts."""
    schema = Schema((Field('task_a', 2), Field('task_b', 1), Field('quiet', 1)))
    topology = Topology.mesh(4)
    revision = 7
    items = [
        field_contribution(schema, 0, revision, 2, {'task_a': [1.0, 2.0]}),
        field_contribution(schema, 1, revision, 4, {'task_a': [3.0, 4.0],
                                                    'task_b': FieldPart([5.0], 2)}),
        field_contribution(schema, 2, revision, 1, {'task_b': FieldPart([-5.0], 2)}),
        # Pure forwarding end: submits no field but still joins every phase.
        field_contribution(schema, 3, revision, 0, {}),
    ]
    result = reduce_fields(items, topology, revision)
    task_a, task_b, quiet = result.fields['task_a'], result.fields['task_b'], result.fields['quiet']
    # Each field is averaged over its own effective sample count.
    assert task_a.examples == 6
    assert isclose(task_a.values[0], 14 / 6) and isclose(task_a.values[1], 20 / 6)
    assert task_b.examples == 4 and task_b.values == (0.0,) and task_b.contributors == (1, 2)
    # A field nobody contributed is distinct from a field whose mean cancels to zero.
    assert quiet.absent and quiet.values is None and quiet.examples == 0 and quiet.contributors == ()
    assert task_b.contributed and task_b.values is not None
    # Every rank, including the pure forwarding rank, sees the same round result.
    assert all(result.rank_outputs[rank] == result.reports for rank in range(4))
    assert result.tensors(3)['quiet'] is None and result.tensors(3)['task_b'] == (0.0,)
    # Absent-field placeholders are dropped: width-1 chunks carry 16B header + 8B/entry.
    counts = [transit.byte_count for phase in result.trace.phases for transit in phase.transits]
    assert counts.count(16) == 6 and sum(counts) == result.trace.bytes_on_links == 528
    assert any(transit.sender == 3 for phase in result.trace.phases for transit in phase.transits)
    # The same scenario is publishable through the round tracker.
    rounds = Rounds(topology, schema, revision=revision)
    for item in items:
        rounds.submit(item)
    published = rounds.publish()
    assert rounds.revision == revision + 1 and rounds.latest is published
    assert published.empty is False and published.fields['quiet'].values is None
    return {
        'task_a': {'examples': task_a.examples, 'mean': list(task_a.values)},
        'task_b': {'examples': task_b.examples, 'mean': list(task_b.values)},
        'quiet': {'examples': 0, 'mean': None, 'status': 'absent'},
        'sparse_bytes': result.trace.bytes_on_links,
        'published_revision': rounds.revision,
    }


def empty_round():
    """A round with no field contribution anywhere is still published and visible."""
    schema = Schema((Field('head', 1), Field('tail', 2)))
    topology = Topology.mesh(3)
    revision = 3
    items = [field_contribution(schema, rank, revision, 0, {}) for rank in range(3)]
    result = reduce_fields(items, topology, revision, algorithm='tree')
    assert result.empty and result.updated is False
    assert all(report.absent and report.values is None and report.examples == 0
               for report in result.reports)
    assert result.agreement.within_tolerance and len(result.trace.phases) == 4
    counts = [transit.byte_count for phase in result.trace.phases for transit in phase.transits]
    assert counts == [16] * 4 and result.trace.bytes_on_links == 64
    rounds = Rounds(topology, schema, revision=revision)
    for item in items:
        rounds.submit(item)
    published = rounds.publish()
    assert rounds.revision == revision + 1 and rounds.latest is published and published.empty
    return {'status': 'empty_published', 'phases': len(result.trace.phases),
            'bytes': result.trace.bytes_on_links, 'revision': rounds.revision}


WORKFLOWS = {work.__name__: work for work in (weighted, uneven_chunks, doubling, non_power_tree,
    disconnected, routed_trace, load_plan, round_publication, conflicting_retry, rounding_agreement,
    sparse_fields, empty_round)}

# Alternative identifiers for the partial-field scenario.
partial_fields = sparse_fields
sparse_round = sparse_fields
field_samples = sparse_fields
field_sparse = sparse_fields
sparse = sparse_fields
partial_contributions = sparse_fields
multi_task_fields = sparse_fields
empty = empty_round
empty_update = empty_round
no_update_round = empty_round

WORKFLOW_ALIASES = {
    'partial_fields': 'sparse_fields',
    'sparse_round': 'sparse_fields',
    'field_samples': 'sparse_fields',
    'sparse_only': 'sparse_fields',
    'field_sparse': 'sparse_fields',
    'sparse': 'sparse_fields',
    'partial_contributions': 'sparse_fields',
    'multi_task_fields': 'sparse_fields',
    'empty': 'empty_round',
    'empty_update': 'empty_round',
    'no_update_round': 'empty_round',
}

if __name__ == '__main__':
    selected = sys.argv[1:] or list(WORKFLOWS)
    payload = {}
    for name in selected:
        canonical = WORKFLOW_ALIASES.get(name, name)
        payload[name] = WORKFLOWS[canonical]()
    print(json.dumps(payload, allow_nan=False))
