"""Field-sparse collective reduction.

Each rank may supply gradients for only a subset of the schema fields, and
every supplied field carries its own effective sample count.  The same ring,
recursive-doubling and tree phase schedules as the dense path are reused;
packets keep a presence mask over chunk positions so absent field entries are
never merged as zeros and never occupy wire bytes.

Weighted sums and division by the per-field effective sample count are two
stages: packets carry ``gradient * field_examples`` and are summed by the
collective; the published :class:`~reducecompass.result.FieldReport` divides
the merged sum by that field's total sample count.
"""

from math import fsum

from .comparison import compare
from .membership import ordered_field_contributions
from .packet import SparsePacket
from .plan import plan_for
from .result import FieldReport, RoundResult
from .timing import schedule_phase
from .trace import PhaseTrace, Trace
from .transfer import transfer_phase
from .wire import Wire


ABSENT = 'absent'
CONTRIBUTED = 'contributed'


def _canonical_zero(value):
    # Make an exact cancellation observable as a plain positive zero.
    return 0.0 if value == 0 else value


def _initial_state(ordered, plan, schema, layout):
    state = []
    for rank, item in enumerate(ordered):
        flat = [None] * schema.width
        for name, part in item.parts.items():
            start, _stop, _field = layout[name]
            for offset, value in enumerate(part.values):
                # Stage one: accumulate sample-weighted numerators.
                flat[start + offset] = value * part.examples
        row = [SparsePacket(tuple(flat[chunk.start:chunk.stop]), frozenset((rank,)))
               for chunk in plan.chunks]
        state.append(row)
    return state


def _trusted_field_mean(ordered, field):
    """Return ``(contributors, total_examples, trusted_mean)``.

    ``trusted_mean`` is ``None`` only when no rank submitted the field.  A
    field submitted with zero total samples has a zero weighted numerator and
    is reported as a contributed zero field with ``examples == 0``.
    """
    contributors = tuple(item.rank for item in ordered if field.name in item.parts)
    total_examples = sum(ordered[rank].parts[field.name].examples for rank in contributors)
    if not contributors:
        return contributors, total_examples, None
    if total_examples == 0:
        return contributors, total_examples, tuple(0.0 for _ in range(field.width))
    means = []
    for index in range(field.width):
        numerator = fsum(ordered[rank].parts[field.name].values[index]
                         * ordered[rank].parts[field.name].examples
                         for rank in contributors)
        means.append(numerator / total_examples)
    return contributors, total_examples, tuple(means)


def reduce_fields(contributions, topology, revision, *, algorithm='ring',
                  wire=Wire(), atol=1e-12, rtol=1e-10):
    """Reduce partial-field rank inputs and publish identical field reports.

    Returns a :class:`RoundResult`.  A round in which no rank supplies any
    field is a valid, visible empty round: every report is ``absent`` with
    ``values=None`` and ``examples=0``.
    """
    ordered = ordered_field_contributions(contributions, topology.ranks, revision)
    schema = ordered[0].schema
    ranks = topology.ranks
    plan = plan_for(algorithm, ranks, schema.width)
    layout = schema.offsets()

    state = _initial_state(ordered, plan, schema, layout)
    phase_traces = []
    for phase in plan.phases:
        byte_counts = {}
        for message in phase.messages:
            packet = state[message.sender][message.chunk]
            # Actual payload: header plus one entry per present gradient slot.
            byte_counts[(message.sender, message.receiver, message.chunk)] = (
                wire.header_bytes + wire.entry_bytes * packet.entries)
        transits = schedule_phase(topology, phase.messages, plan.chunks, wire, byte_counts)
        phase_traces.append(PhaseTrace(phase.name, transits))
        transfer_phase(state, phase)
    trace = Trace(tuple(phase_traces))

    required = frozenset(range(ranks))
    if any(packet.sources != required for row in state for packet in row):
        raise RuntimeError('collective ended with incomplete rank provenance')

    rank_flats = [tuple(value for packet in row for value in packet.values) for row in state]

    rank_reports = [[] for _ in range(ranks)]
    actual_compact = [[] for _ in range(ranks)]
    trusted_compact = []
    for field in schema.fields:
        start, stop, _ = layout[field.name]
        contributors, total_examples, trusted_mean = _trusted_field_mean(ordered, field)
        if trusted_mean is None:
            report = FieldReport(field.name, field.width, 0, None, ABSENT, ())
            for rank in range(ranks):
                rank_reports[rank].append(report)
            continue
        trusted_compact.extend(trusted_mean)
        for rank in range(ranks):
            merged = rank_flats[rank][start:stop]
            if total_examples > 0:
                mean = tuple(_canonical_zero(slot / total_examples) for slot in merged)
            else:
                # Every supplied part carried zero samples, so all numerators are zero.
                mean = tuple(0.0 for _ in merged)
            report = FieldReport(field.name, field.width, total_examples, mean,
                                 CONTRIBUTED, contributors)
            rank_reports[rank].append(report)
            actual_compact[rank].extend(mean)

    rank_outputs = tuple(tuple(reports) for reports in rank_reports)
    agreement = compare(tuple(tuple(values) for values in actual_compact),
                        tuple(trusted_compact), atol=atol, rtol=rtol)
    reports = rank_outputs[0]
    empty = all(report.status == ABSENT for report in reports)
    return RoundResult(revision, schema, algorithm, reports, rank_outputs,
                       agreement, trace, empty)


# Descriptive aliases.
reduce_sparse = reduce_fields
sparse_reduce = reduce_fields
reduce_sparse_fields = reduce_fields
sparse_reduce_fields = reduce_fields
field_reduce = reduce_fields
