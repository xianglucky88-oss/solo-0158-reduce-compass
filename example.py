"""Collective communication variants on deterministic local inputs."""
from math import isclose
import json
import sys

from reducecompass import (DirectionRounds, Field, LinearShape, Link, Rounds, Schema, Topology,
                           compare_workloads, contribution, direction_for, hot_links, linear_contribution,
                           linear_direction, plan_direction, plan_for, rank_plans, reduce, simulate,
                           split_chunks)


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


def linear_fixture(ranks=4, revision=2, inputs=3, outputs=2, samples=2, scale=1.0):
    shape = LinearShape(inputs, outputs)
    items = []
    for rank in range(ranks):
        activations, backwards = {}, {}
        for sample in range(samples):
            identity = f'sample-{sample}'
            activations[identity] = [scale * (1.0 + rank + 0.25 * sample + 0.1 * i) for i in range(inputs)]
            backwards[identity] = [scale * (0.5 * rank - 0.2 * sample + 0.3 * o) for o in range(outputs)]
        # The backward rows deliberately arrive in the opposite order from the
        # activation rows; sample identity is what keeps the two streams paired.
        items.append(linear_contribution(shape, rank, revision, activations,
                                         list(reversed(backwards.items())))
        )
    return shape, items


def damped_direction():
    shape, items = linear_fixture()
    topology = Topology.mesh(4)
    rounds = DirectionRounds(topology, shape, revision=2, damping=0.4)
    for item in items:
        rounds.submit(item)
    direction = rounds.publish()
    assert direction.agreement.within_tolerance
    assert all(direction.rank_outputs[0] == copy for copy in direction.rank_outputs)
    assert direction.residual < 1e-9, direction.residual
    assert len(direction.values) == shape.inputs * shape.outputs
    # An undamped solve and a damped one are not the same direction.
    _, _, undamped = linear_direction(tuple(sorted(items, key=lambda item: item.rank)), 0.0)
    assert any(abs(a - b) > 1e-6 for a, b in zip(direction.values, undamped))
    return {'damping': direction.damping, 'residual': direction.residual,
            'rows': [list(row) for row in direction.matrix()]}


def direction_publication():
    shape, items = linear_fixture()
    rounds = DirectionRounds(Topology.mesh(4), shape, revision=2, damping=0.1)
    for item in items[1:]:
        rounds.submit(item)
    try:
        rounds.publish()
    except ValueError:
        assert rounds.missing == (0,) and rounds.latest is None
    else:
        raise AssertionError('an incomplete direction round published')
    rounds.submit(items[0])
    rounds.submit(items[0])
    published = rounds.publish()
    assert rounds.revision == 3 and published.revision == 2 and rounds.latest is published
    conflicting = linear_contribution(shape, 0, 2, {'sample-0': [1.0, 2.0, 3.0]},
                                      {'sample-0': [4.0, 5.0]})
    rounds2 = DirectionRounds(Topology.mesh(4), shape, revision=2, damping=0.1)
    rounds2.submit(items[0])
    try:
        rounds2.submit(conflicting)
    except ValueError:
        assert rounds2.missing == (1, 2, 3)
    else:
        raise AssertionError('a conflicting signal row replaced the first submission')
    return {'revision': rounds.revision, 'missing': list(rounds2.missing)}


def direction_communication():
    shape = LinearShape(3, 2)
    sizes = []
    for samples in (1, 3, 17):
        _, items = linear_fixture(samples=samples)
        direction = direction_for(items, Topology.mesh(4), 2, 0.2)
        sizes.append(direction.trace.bytes_on_links)
    assert len(set(sizes)) == 1, sizes
    shape2, items2 = linear_fixture(inputs=5, outputs=2)
    factors, _, _ = linear_direction(tuple(sorted(items2, key=lambda item: item.rank)), 0.2)
    assert factors.extra_memory == shape2.inputs ** 2 + shape2.outputs ** 2
    plan = plan_direction(4, shape)
    names = [phase.name for phase in plan.phases]
    assert names[0].startswith('gather') and names[-1].startswith('publish')
    return {'constant_bytes': sizes, 'extra_memory': factors.extra_memory, 'phases': names}


WORKFLOWS = {work.__name__: work for work in (weighted, uneven_chunks, doubling, non_power_tree,
    disconnected, routed_trace, load_plan, round_publication, conflicting_retry, rounding_agreement,
    damped_direction, direction_publication, direction_communication)}

if __name__ == '__main__':
    selected = sys.argv[1:] or WORKFLOWS
    print(json.dumps({name: WORKFLOWS[name]() for name in selected}, allow_nan=False))
