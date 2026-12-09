"""Collective communication variants on deterministic local inputs."""
from math import isclose
import json
import sys

from reducecompass import (Field, Link, Rounds, Schema, SparsemaxRound, Topology,
                           centralized_sparsemax, compare_workloads, contribution,
                           hot_links, plan_for, rank_plans, reduce, run_sparsemax_round,
                           shard_scores, simulate, split_chunks)


SPARSE_WORKFLOW_ALIASES = {
    'sparsemax_sharded': 'sparsemax',
    'sharded_sparsemax': 'sparsemax',
    'sparsemax_round': 'sparsemax',
    'sharded_sparsemax_round': 'sparsemax',
    'sparsemax_loss': 'sparsemax',
    'sparse': 'sparsemax',
    'sharded': 'sparsemax',
    'distributed_sparsemax': 'sparsemax',
}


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


def sparsemax():
    """Sharded class scores across workers: complete-batch gate, routed gradients."""
    sample_ids = (101, 202, 303, 404, 505)
    labels_by_id = {101: 2, 202: 0, 303: 5, 404: 1, 505: 3}
    labels = tuple(labels_by_id[sample_id] for sample_id in sample_ids)
    # Three workers own an uneven partition of the six global classes.
    shards = ((0, 1), (2,), (3, 4, 5))
    rows = (
        (1.0, 2.0, 5.0, 0.0, -1.0, 3.0),    # label 2 is the clear winner
        (4.0, 3.0, 3.0, 1.0, 0.0, -2.0),    # tie on classes 1 and 2
        (0.5, -0.5, 1.0, 2.0, 2.0, 0.2),    # label 5 sits outside the support
        (2.0, 2.5, 1.5, 0.0, -1.0, 0.5),
        (-1.0, 0.0, 0.5, 3.0, 2.5, 2.5),    # tie on classes 4 and 5
    )
    oracle = centralized_sparsemax(rows, labels)

    rounds = SparsemaxRound(sample_ids, labels_by_id, shards)
    for worker, classes in enumerate(shards):
        rounds.submit(worker, [[row[class_id] for class_id in classes] for row in rows])
    result = rounds.publish()
    assert rounds.latest is result and rounds.revision == 1 and result.revision == 0

    # Equal-weight mean loss and every routed gradient match centralized training.
    assert isclose(result.loss, oracle.loss, abs_tol=1e-12, rel_tol=1e-12)
    assert isclose(result.squared_loss, oracle.squared_loss, abs_tol=1e-12)
    assert isclose(result.fy_loss, oracle.fy_loss, abs_tol=1e-10)
    assert isclose(result.paper_loss, oracle.paper_loss, abs_tol=1e-10)
    assert all(isclose(got, expected, abs_tol=1e-12)
               for got, expected in zip(result.per_sample_loss, oracle.per_sample_loss))
    global_gradients = result.global_gradients()
    max_gradient_error = max(abs(got - expected)
                             for got_row, expected_row in zip(global_gradients, oracle.gradients)
                             for got, expected in zip(got_row, expected_row))
    assert max_gradient_error < 1e-10
    # Routing keeps the original sample id and global class id on every endpoint.
    for i, sample_id in enumerate(sample_ids):
        for worker, classes in enumerate(shards):
            for position, class_id in enumerate(classes):
                routed = result.gradients.at(worker, sample_id, class_id)
                assert isclose(routed, oracle.gradients[i][class_id], abs_tol=1e-12)
                assert isclose(result.gradients.for_worker(worker)[i][position],
                               oracle.gradients[i][class_id], abs_tol=1e-12)

    # One-shot functional entry with the shard_scores helper agrees as well.
    one_shot = run_sparsemax_round(sample_ids, labels, shards, shard_scores(rows, shards))
    assert isclose(one_shot.loss, oracle.loss, abs_tol=1e-12)
    assert max(abs(a - b) for a, b in zip(one_shot.global_gradients(), oracle.gradients)
               for a, b in zip(a, b)) < 1e-10

    # Class reordering plus a different worker assignment must be identical once
    # gradients are mapped back to the original class identities.
    perm = (4, 0, 5, 1, 3, 2)  # new class id k == original class perm[k]
    inverse = [0] * len(perm)
    for new_id, old_id in enumerate(perm):
        inverse[old_id] = new_id
    reordered_rows = tuple(tuple(row[old] for old in perm) for row in rows)
    reordered_labels = tuple(inverse[label] for label in labels)
    reassigned_shards = ((0, 1), (2,), (3, 4), (5,))  # W=4, different cut
    reordered = SparsemaxRound(tuple(range(len(sample_ids))), reordered_labels, reassigned_shards)
    for worker, classes in enumerate(reassigned_shards):
        reordered.submit(worker, [[row[c] for c in classes] for row in reordered_rows])
    reordered_result = reordered.publish()
    permutation_error = 0.0
    for i in range(len(sample_ids)):
        remapped = [0.0] * len(perm)
        new_global = reordered_result.global_gradients()[i]
        for new_id, old_id in enumerate(perm):
            remapped[old_id] = new_global[new_id]
        permutation_error = max(permutation_error,
                                max(abs(a - b) for a, b in zip(remapped, oracle.gradients[i])))
    assert permutation_error < 1e-10
    assert isclose(reordered_result.loss, oracle.loss, abs_tol=1e-10)

    # Reassignment without reordering, including a two-worker uneven cut.
    two_worker_shards = ((0, 1, 2), (3, 4, 5))
    reassigned = run_sparsemax_round(tuple(range(len(rows))), labels, two_worker_shards,
                                     shard_scores(rows, two_worker_shards))
    assert max(abs(a - b) for a, b in zip(reassigned.global_gradients(), oracle.gradients)
               for a, b in zip(a, b)) < 1e-10

    # Completeness gate: a missing worker refuses to publish and leaves no result.
    incomplete = SparsemaxRound(sample_ids, labels_by_id, shards)
    incomplete.submit(0, [[row[c] for c in shards[0]] for row in rows])
    incomplete.submit(1, [[row[c] for c in shards[1]] for row in rows])
    assert incomplete.missing == (2,) and incomplete.latest is None
    try:
        incomplete.publish()
    except ValueError:
        pass
    else:
        raise AssertionError('incomplete Sparsemax round was published')
    assert incomplete.latest is None

    # Invalid width, non-finite values, partition gaps and conflicts are rejected.
    bad_width = SparsemaxRound(sample_ids, labels_by_id, shards)
    try:
        bad_width.submit(0, [[row[c] for c in shards[0]] + [0.0] for row in rows])
    except ValueError:
        pass
    else:
        raise AssertionError('wrong shard width accepted')
    try:
        SparsemaxRound(sample_ids, labels_by_id, ((0, 1), (2,), (4, 5)))
    except ValueError:
        pass
    else:
        raise AssertionError('class partition with a gap accepted')
    try:
        SparsemaxRound(sample_ids, labels_by_id, ((0, 1), (1, 2), (3, 4, 5)))
    except ValueError:
        pass
    else:
        raise AssertionError('duplicate class ownership accepted')
    conflict = SparsemaxRound(sample_ids, labels_by_id, shards)
    conflict.submit(0, [[row[c] for c in shards[0]] for row in rows])
    conflicting_rows = [list(row) for row in
                        [[row[c] for c in shards[0]] for row in rows]]
    conflicting_rows[0][0] += 1.0
    try:
        conflict.submit(0, conflicting_rows)
    except ValueError:
        pass
    else:
        raise AssertionError('conflicting score shard replaced the first submission')

    # Message-size invariant: fixed N and W, growing K leaves the largest
    # single cross-worker payload width (and total byte count) unchanged.
    fixed_samples, fixed_workers = 4, 4
    width_profile = {}
    byte_profile = {}
    for class_count in (8, 64, 256, 1024):
        wide_shards = tuple(tuple(range(w * class_count // fixed_workers,
                                        (w + 1) * class_count // fixed_workers))
                            for w in range(fixed_workers))
        wide_labels = tuple(i % class_count for i in range(fixed_samples))
        wide_rows = [[(i * 13 + c * 7) % 17 - 8 + 0.07 * ((c * 3) % 5)
                      for c in range(class_count)] for i in range(fixed_samples)]
        scaled = SparsemaxRound(tuple(range(fixed_samples)), wide_labels, wide_shards,
                                bisect_iterations=40, refine_iterations=3)
        for worker, classes in enumerate(wide_shards):
            scaled.submit(worker, [[row[c] for c in classes] for row in wide_rows])
        scaled_result = scaled.publish()
        width_profile[class_count] = scaled_result.trace.max_width
        byte_profile[class_count] = scaled_result.trace.total_bytes
        assert all(message.width <= 5 * fixed_samples for message in scaled_result.trace.messages)
    assert set(width_profile.values()) == {5 * fixed_samples}
    assert len(set(byte_profile.values())) == 1

    return {
        'samples': len(sample_ids),
        'classes': len(rows[0]),
        'workers': len(shards),
        'loss': result.loss,
        'max_gradient_error': max_gradient_error,
        'per_sample_loss': list(result.per_sample_loss),
        'reordered_max_error': permutation_error,
        'two_worker_max_error': max(
            abs(a - b) for a, b in zip(reassigned.global_gradients(), oracle.gradients)
            for a, b in zip(a, b)),
        'message_max_width_by_classes': width_profile,
        'message_bytes_by_classes': byte_profile,
        'messages': len(result.trace.messages),
    }


WORKFLOWS = {work.__name__: work for work in (weighted, uneven_chunks, doubling, non_power_tree,
    disconnected, routed_trace, load_plan, round_publication, conflicting_retry, rounding_agreement,
    sparsemax)}

if __name__ == '__main__':
    requested = sys.argv[1:] or list(WORKFLOWS)
    report = {}
    for name in requested:
        canonical = SPARSE_WORKFLOW_ALIASES.get(name, name)
        if canonical not in WORKFLOWS:
            raise SystemExit(f'unknown workflow: {name}')
        report[name] = WORKFLOWS[canonical]()
    print(json.dumps(report, allow_nan=False))
