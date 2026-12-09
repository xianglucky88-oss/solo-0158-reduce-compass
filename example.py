"""Collective communication variants on deterministic local inputs."""
from math import isclose
import json
import sys

from reducecompass import (BatchNormConfig, BatchNormRounds, BatchNormShard, Field, Link, Rounds,
                          Schema, Topology, batch_norm, batch_norm_reference, batch_statistics,
                          compare_workloads, contribution, hot_links, plan_for, rank_plans, reduce,
                          simulate, split_chunks)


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


def sharding_invariant_batch_norm():
    rows = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0], [9.0, 10.0], [11.0, 12.0]]
    gradients = [[0.1 * (i + 1), -0.2 * (i + 1)] for i in range(len(rows))]
    layouts = [(2, 1), (1, 4), (0, 3), (3, 0)]
    shards, cursor = [], 0
    for rank, (examples, padding) in enumerate(layouts):
        activations = tuple(rows[cursor:cursor + examples]) + tuple([[99.0, 99.0]] * padding)
        output_gradients = tuple(gradients[cursor:cursor + examples]) + tuple([[99.0, 99.0]] * padding)
        shards.append(BatchNormShard(rank, examples, activations, output_gradients))
        cursor += examples
    topology = Topology.mesh(4)
    result = batch_norm(shards, [1.0, 2.0], [0.5, -0.5], topology, algorithm='ring', revision=0)
    reference = batch_norm_reference(shards, [1.0, 2.0], [0.5, -0.5])
    assert result.agreement.within_tolerance

    def close(left, right):
        return all(isclose(a, b, abs_tol=1e-12) for a, b in zip(left, right, strict=True))

    assert close(result.stats.mean, reference.stats.mean)
    assert close(result.stats.variance, reference.stats.variance)
    assert close(result.scale_gradients, reference.scale_gradients)
    assert close(result.bias_gradients, reference.bias_gradients)
    for rank in range(4):
        assert close(tuple(value for row in result.output(rank) for value in row),
                     tuple(value for row in reference.outputs[rank] for value in row))
        assert close(tuple(value for row in result.input_gradient(rank) for value in row),
                     tuple(value for row in reference.input_gradients[rank] for value in row))
    assert result.stats.variance[0] == 35 / 3
    few = [BatchNormShard(rank, 1, ([float(rank), 1.0],)) for rank in range(4)]
    many = [BatchNormShard(rank, 5, tuple([float(rank + row), 1.0] for row in range(5))) for rank in range(4)]
    assert (batch_norm(few, [1.0, 1.0], [0.0, 0.0], topology).communication_bytes
            == batch_norm(many, [1.0, 1.0], [0.0, 0.0], topology).communication_bytes)
    return {'variance': result.stats.variance, 'communication_bytes': result.communication_bytes,
            'max_absolute_error': result.agreement.max_absolute_error}


def running_batch_statistics():
    topology = Topology.mesh(4)
    rounds = BatchNormRounds(topology, BatchNormConfig(2, momentum=0.5), [1.0, 1.0], [0.0, 0.0])
    for step in range(2):
        for rank in range(4):
            rounds.submit(BatchNormShard(rank, 2, ((step + rank, step + rank + 1.0), (step + rank + 2.0, step + rank + 3.0)),
                                         ((0.1, 0.2), (0.3, 0.4))))
        rounds.commit()
    assert rounds.revision == 2 and rounds.running.tracked == 2
    assert rounds.running.applied_revision == 1
    return {'revision': rounds.revision, 'tracked': rounds.running.tracked,
            'running_mean': rounds.running.mean}


WORKFLOWS = {work.__name__: work for work in (weighted, uneven_chunks, doubling, non_power_tree,
    disconnected, routed_trace, load_plan, round_publication, conflicting_retry, rounding_agreement,
    sharding_invariant_batch_norm, running_batch_statistics)}



if __name__ == '__main__':
    selected = sys.argv[1:] or WORKFLOWS
    print(json.dumps({name: WORKFLOWS[name]() for name in selected}, allow_nan=False))
