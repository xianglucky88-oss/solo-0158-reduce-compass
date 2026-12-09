"""Collective communication variants on deterministic local inputs."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from math import isclose, sin, cos
import json

from reducecompass import (CtcRound, Recording, Segment, Field, Link, Rounds, Schema, Topology,
                           compare_workloads, contribution, ctc_loss_and_grad, hot_links, plan_for,
                           rank_plans, reduce, run_ctc_batch, simulate, split_chunks)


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


def _demo_scores(seed, frames, classes):
    """Deterministic raw (pre-softmax) class scores for the CTC demo."""
    return [[round(1.2 * sin((t + 1) * (c + 1) * 0.7 + seed)
                   + 0.6 * cos((t + 2) * (c + 2) * 0.31 + seed * 2), 6)
             for c in range(classes)] for t in range(frames)]


def ctc_segmented():
    """Sharded whole-sentence CTC: any boundaries/ownership/order match full CTC."""
    classes = 5
    specs = [
        Recording('recording-0', (1, 2, 3), 10, classes=classes),
        Recording('recording-1', (2, 1, 4), 8, classes=classes),
    ]
    raw = {spec.id: _demo_scores(3 + index, spec.frames, classes) for index, spec in enumerate(specs)}
    reference = {spec.id: ctc_loss_and_grad(raw[spec.id], spec.transcript, spec.blank) for spec in specs}
    expected_loss = sum(item.loss for item in reference.values()) / len(specs)

    layouts = [
        [('recording-0', 'worker-A', 0, 4), ('recording-0', 'worker-B', 4, 10),
         ('recording-1', 'worker-B', 0, 3), ('recording-1', 'worker-C', 3, 8)],
        [('recording-0', 'worker-C', 0, 2), ('recording-0', 'worker-A', 2, 7),
         ('recording-0', 'worker-B', 7, 10), ('recording-1', 'worker-A', 0, 8)],
        [('recording-0', 'worker-B', 0, 10),
         ('recording-1', 'worker-C', 0, 4), ('recording-1', 'worker-A', 4, 8)],
    ]
    arrival_orders = [(3, 0, 2, 1), (2, 0, 3, 1), (1, 2, 0)]
    summary = None
    worst_loss_error = 0.0
    worst_grad_error = 0.0
    for layout, order in zip(layouts, arrival_orders):
        round_ = CtcRound(specs)
        segments = [Segment(rid, worker, start, end, raw[rid][start:end])
                    for rid, worker, start, end in layout]
        for index in order:  # submissions arrive in a different order each time
            round_.submit(segments[index])
        publication = round_.publish()
        assert round_.latest is publication and round_.revision == 1
        assert isclose(publication.loss, expected_loss, rel_tol=1e-12, abs_tol=1e-12)
        for spec in specs:
            rid = spec.id
            worst_loss_error = max(worst_loss_error, abs(publication.recording_losses[rid] - reference[rid].loss))
            for frame in range(spec.frames):
                for c in range(classes):
                    worst_grad_error = max(
                        worst_grad_error,
                        abs(publication.recording_gradients[rid][frame][c] - reference[rid].gradients[frame][c]))
        assert worst_grad_error < 1e-10
        if summary is None:
            summary = publication.communication_summary()
            first = publication

    # Traffic invariance: same transcripts/workers/segment count, 10x frames.
    def traffic_for(frames):
        scaled_specs = [Recording('recording-0', (1, 2, 3), frames, classes=classes),
                        Recording('recording-1', (2, 1, 4), frames, classes=classes)]
        scores = {spec.id: _demo_scores(9, frames, classes) for spec in scaled_specs}
        mid = frames // 2
        segments = [
            Segment('recording-0', 'worker-A', 0, mid, scores['recording-0'][:mid]),
            Segment('recording-0', 'worker-B', mid, frames, scores['recording-0'][mid:]),
            Segment('recording-1', 'worker-B', 0, mid, scores['recording-1'][:mid]),
            Segment('recording-1', 'worker-C', mid, frames, scores['recording-1'][mid:]),
        ]
        publication = run_ctc_batch(scaled_specs, segments)
        return publication.communication_summary()['wire_bytes'], publication.trace.payload_floats

    bytes_small, floats_small = traffic_for(10)
    bytes_large, floats_large = traffic_for(100)
    assert bytes_small == bytes_large and floats_small == floats_large
    raw_score_bytes_at_100_frames = 2 * 100 * classes * 8
    assert bytes_large < raw_score_bytes_at_100_frames  # traffic does not scale with frames

    # A round missing a frame range must not publish.
    broken = CtcRound([Recording('broken', (1, 2), 6, classes=classes)])
    broken_scores = _demo_scores(21, 6, classes)
    broken.submit(Segment('broken', 'worker-A', 0, 4, broken_scores[:4]))
    try:
        broken.publish()
    except ValueError as error:
        assert 'missing_tail' in str(error)
        assert broken.latest is None and broken.missing == ('broken',)
    else:
        raise AssertionError('incomplete CTC round was published')

    return {
        'batch_loss': first.loss,
        'reference_batch_loss': expected_loss,
        'max_loss_error': worst_loss_error,
        'max_gradient_error': worst_grad_error,
        'boundary_layouts_checked': len(layouts),
        'messages': first.message_count,
        'wire_bytes': first.communication_bytes,
        'payload_floats': first.trace.payload_floats,
        'boundary_widths': summary['boundary_widths'],
        'traffic_bytes_T10': bytes_small,
        'traffic_bytes_T100': bytes_large,
        'traffic_flat_across_frames': bytes_small == bytes_large,
        'worker_frame_keys': {
            worker: sorted('%s#%d' % (rid, frame) for rid, frame in bundle)
            for worker, bundle in first.gradients.items()
        },
    }


WORKFLOWS = {work.__name__: work for work in (weighted, uneven_chunks, doubling, non_power_tree,
    disconnected, routed_trace, load_plan, round_publication, conflicting_retry, rounding_agreement,
    ctc_segmented)}

WORKFLOW_ALIASES = {
    'ctc': 'ctc_segmented',
    'ctc_loss': 'ctc_segmented',
    'ctc_segment': 'ctc_segmented',
    'ctc_segments': 'ctc_segmented',
    'ctc_shard': 'ctc_segmented',
    'ctc_sharding': 'ctc_segmented',
    'ctc_round': 'ctc_segmented',
    'segmented_ctc': 'ctc_segmented',
    'segmented_ctc_loss': 'ctc_segmented',
    'segment_ctc': 'ctc_segmented',
    'sharded_ctc': 'ctc_segmented',
    'distributed_ctc': 'ctc_segmented',
    'distributed_ctc_loss': 'ctc_segmented',
    'frame_segments': 'ctc_segmented',
    'whole_sentence_ctc': 'ctc_segmented',
}

if __name__ == '__main__':
    requested = sys.argv[1:] or list(WORKFLOWS)
    output = {}
    for name in requested:
        canonical = WORKFLOW_ALIASES.get(name, name)
        if canonical not in WORKFLOWS:
            raise SystemExit(
                "unknown workflow %r; available: %s; ctc aliases: %s"
                % (name, ", ".join(WORKFLOWS), ", ".join(sorted(WORKFLOW_ALIASES))))
        output[name] = WORKFLOWS[canonical]()
    print(json.dumps(output, allow_nan=False))
