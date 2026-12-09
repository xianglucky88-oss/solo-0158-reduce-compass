"""Collective communication variants on deterministic local inputs."""
from math import isclose
import json
import sys

from reducecompass import (CodebookEndpoint, Topology, Field, Link, Rounds, Schema,
                           codebook_round, compare_workloads, contribution, encode_rows,
                           hot_links, nearest_code, plan_for, rank_plans, reduce, simulate,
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


def codebook():
    """Distributed weighted codebook fit; one new book and same-round codes."""
    initial = [(0.0, 0.0), (10.0, 0.0), (0.0, 10.0), (100.0, 100.0)]
    endpoints = [
        CodebookEndpoint(0, [(1.0, 0.0), (0.0, 1.0), (10.0, 0.0), (5.0, 5.0)],
                         [2.0, 3.0, 1.0, 0.0]),
        CodebookEndpoint(1, [(0.0, 10.0), (1.0, 1.0), (2.0, 0.0), (100.0, 100.0)],
                         [4.0, 1.0, 2.0, 0.0]),
    ]
    result = codebook_round(initial, endpoints, revision=4, topology=Topology.mesh(2))

    # Group 0 is the weighted centroid of the rows the INITIAL book sent to 0;
    # word 3 only receives a zero-weight row and therefore keeps its old value.
    assert all(isclose(a, b, abs_tol=1e-12)
               for got, expected in zip(result.codebook, [(7 / 8, 4 / 8), (10, 0), (0, 10), (100, 100)])
               for a, b in zip(got, expected))
    assert result.initial_codes == ((0, 0, 1, 0), (2, 0, 0, 3))
    # The three-way equidistant row (5, 5) goes to the smaller index 0.
    assert nearest_code((5.0, 5.0), [(100.0, 100.0), (10.0, 0.0), (0.0, 10.0)]) == 1
    # Every endpoint's published codes are nearest encoding against the NEW book.
    assert all(result.codes[p] == encode_rows(shard.embeddings, result.codebook)
               for p, shard in enumerate(endpoints))
    # Full-batch weighted mean squared error is consistent with the new book.
    expected_mse = 6.875 / 13
    assert isclose(result.mean_squared_error, expected_mse, abs_tol=1e-12)
    assert result.agreement.within_tolerance

    # Fixed K=4, D=2, P=2: multiplying the sample count must not move traffic.
    def scaled(repeats):
        large = [
            CodebookEndpoint(0, endpoints[0].embeddings * repeats, endpoints[0].weights * repeats),
            CodebookEndpoint(1, endpoints[1].embeddings * repeats, endpoints[1].weights * repeats),
        ]
        return codebook_round(initial, large, topology=Topology.mesh(2))

    small, large = result, scaled(16)
    assert small.traffic.stat_width == 4 * (2 + 1) == 12
    assert large.sample_count == small.sample_count * 16
    assert large.bytes_on_links == small.bytes_on_links
    assert large.ticks == small.ticks
    # The enlarged batch refits to the same weighted centroids.
    assert all(isclose(a, b, abs_tol=1e-12)
               for left, right in zip(small.codebook, large.codebook) for a, b in zip(left, right))

    return {
        'revision': result.revision,
        'endpoint_count': result.ranks,
        'sample_count': result.sample_count,
        'initial_codebook': [list(word) for word in result.initial_codebook],
        'codebook': [list(word) for word in result.codebook],
        'initial_codes': [list(codes) for codes in result.initial_codes],
        'codes': [list(codes) for codes in result.codes],
        'group_weights': list(result.group_weights),
        'mean_squared_error': result.mean_squared_error,
        'fit_mean_squared_error': result.fit_mean_squared_error,
        'total_weight': result.total_weight,
        'tie_choice_smaller_index': nearest_code((5.0, 5.0),
                                                 [(100.0, 100.0), (10.0, 0.0), (0.0, 10.0)]),
        'traffic': {
            'algorithm': result.algorithm,
            'stat_width': result.traffic.stat_width,
            'codebook_entries': result.traffic.codebook_entries,
            'messages': result.traffic.message_count,
            'bytes_on_links': result.bytes_on_links,
            'ticks': result.ticks,
        },
        'scale_invariance': {
            'samples_small': small.sample_count,
            'samples_large': large.sample_count,
            'bytes_small': small.bytes_on_links,
            'bytes_large': large.bytes_on_links,
            'bytes_equal': large.bytes_on_links == small.bytes_on_links,
            'ticks_equal': large.ticks == small.ticks,
        },
    }


WORKFLOWS = {work.__name__: work for work in (weighted, uneven_chunks, doubling, non_power_tree,
    disconnected, routed_trace, load_plan, round_publication, conflicting_retry, rounding_agreement,
    codebook)}

WORKFLOW_ALIASES = {
    'codebook_fit': codebook,
    'distributed_codebook': codebook,
    'codebook_update': codebook,
    'quantization': codebook,
    'quantize': codebook,
}

if __name__ == '__main__':
    selected = sys.argv[1:] or WORKFLOWS

    def resolve(name):
        return WORKFLOW_ALIASES.get(name) or WORKFLOWS[name]

    names = [resolve(name) for name in selected]
    print(json.dumps({name: work() for name, work in zip(selected, names)}, allow_nan=False))
