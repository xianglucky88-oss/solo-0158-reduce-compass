"""Distributed collection, central damped K-FAC solve and direction publication.

Each rank reduces its local sample stream into a fixed-width statistics row: the
uncentered second moment of its activations, the uncentered second moment of its
backwards and the weighted gradient it would contribute.  The row width is
``in**2 + out**2 + in*out + 1`` and does not depend on how many samples the rank
holds.  A tree gather brings those rows to a central rank, which builds the
global weighted K-FAC curvature, adds one uniform damping value to every
diagonal element and solves ``(K + d I) U = G``.  The finished direction is then
broadcast from the central rank in a separate phase.

Rows never move, so the bytes crossing the wire are independent of the local
sample count; the only curvature state beyond the model-sized gradient is the
two factor squares.
"""
from dataclasses import dataclass
from math import isfinite

from .comparison import Agreement, compare
from .curvature import (damped_update_direction, direction_residual, factors_from_statistics,
                        gradient_from_statistics, local_statistics, statistics_width)
from .chunks import Chunk
from .linear import LinearContribution, LinearShape, ordered_linear_contributions
from .messages import Message, Phase
from .packet import Packet
from .plan import Plan
from .simulation import simulate
from .transfer import transfer_phase
from .wire import Wire


def _positive_damping(damping):
    if type(damping) is not int and type(damping) is not float:
        raise ValueError('damping must be a real number')
    value = float(damping)
    if not isfinite(value) or not value > 0.0:
        raise ValueError('damping must be finite and strictly positive')
    return value


def plan_direction(ranks, shape):
    """A gather-to-root plan followed by one direction broadcast.

    Chunk 0 carries the fixed-width statistics and chunk 1 carries the finished
    direction.  Every phase touches a constant number of bytes per rank once the
    layer width is fixed; no phase depends on the number of samples trained.
    """
    if not isinstance(shape, LinearShape):
        raise ValueError('a direction plan needs a linear shape')
    if type(ranks) is not int or ranks < 1:
        raise ValueError('a direction plan needs a positive rank count')
    stats = statistics_width(shape)
    direction = shape.inputs * shape.outputs
    chunks = (Chunk(0, 0, stats), Chunk(1, stats, stats + direction))
    phases = []
    stride, step = 1, 0
    while stride < ranks:
        phases.append(Phase(f'gather-{step}',
                            tuple(Message(sender + stride, sender, 0, True)
                                  for sender in range(0, ranks - stride, 2 * stride))))
        stride *= 2
        step += 1
    stride, step = 1, 0
    while stride < ranks:
        phase = Phase(f'publish-{step}',
                      tuple(Message(sender, sender + stride, 1, False)
                            for sender in range(min(stride, ranks - stride))
                            if sender + stride < ranks))
        if phase.messages:
            phases.append(phase)
            step += 1
        stride *= 2
    return Plan('kfac', ranks, stats + direction, chunks, tuple(phases))


@dataclass(frozen=True, slots=True)
class Direction:
    """The published, damped K-FAC update for one revision of a linear layer."""

    revision: int
    shape: LinearShape
    damping: float
    values: tuple[float, ...]
    rank_outputs: tuple[tuple[float, ...], ...]
    agreement: Agreement
    residual: float
    trace: object

    def matrix(self, rank=0):
        """The direction as ``(out, in)`` rows for a published rank copy."""
        if type(rank) is not int or not 0 <= rank < len(self.rank_outputs):
            raise IndexError('rank outside direction')
        values = self.rank_outputs[rank]
        width = self.shape.inputs
        return tuple(tuple(values[o * width:(o + 1) * width]) for o in range(self.shape.outputs))


def _collect(plan, ordered, topology, damping, wire, atol, rtol):
    trace = simulate(plan, topology, wire=wire)
    root = 0
    required = frozenset(range(plan.ranks))
    state = [[Packet(local_statistics(item), frozenset((item.rank,))), None] for item in ordered]
    gather = [phase for phase in plan.phases if phase.name.startswith('gather-')]
    publish = [phase for phase in plan.phases if phase.name.startswith('publish-')]
    for phase in gather:
        transfer_phase(state, phase)
    gathered = state[root][0]
    if gathered.sources != required:
        raise RuntimeError('the central rank did not receive every statistics row')
    shape = ordered[0].shape
    factors = factors_from_statistics(shape, gathered.values)
    gradient = gradient_from_statistics(shape, gathered.values)
    direction = damped_update_direction(factors, gradient, damping)
    state[root][1] = Packet(direction, required)
    for phase in publish:
        transfer_phase(state, phase)
    outputs = tuple(tuple(packet.values) for packets in state for packet in packets[1:])
    agreement = compare((output for output in outputs), direction, atol=atol, rtol=rtol)
    return factors, gradient, direction, outputs, trace, agreement


def execute_direction(ordered, damping, topology, *, wire=Wire(), atol=1e-12, rtol=1e-10):
    """Run the full gather/solve/publish cycle over already-ordered contributions."""
    damping = _positive_damping(damping)
    if not ordered:
        raise ValueError('a direction needs at least one contribution')
    shape = ordered[0].shape
    plan = plan_direction(topology.ranks, shape)
    if topology.ranks != len(ordered):
        raise ValueError('collective and topology have different rank counts')
    factors, gradient, direction, outputs, trace, agreement = _collect(
        plan, ordered, topology, damping, wire, atol, rtol)
    if not agreement.within_tolerance:
        raise ArithmeticError('published directions disagree across ranks')
    residual = direction_residual(factors, direction, gradient, damping)
    return Direction(ordered[0].revision, shape, damping, direction, outputs, agreement,
                     residual, trace)


def direction_for(contributions, topology, revision, damping, *, wire=Wire(), atol=1e-12,
                  rtol=1e-10):
    """Validate one contribution per rank then publish the damped direction."""
    ordered = ordered_linear_contributions(contributions, topology.ranks, revision)
    return execute_direction(ordered, damping, topology, wire=wire, atol=atol, rtol=rtol)


class DirectionRounds:
    """Collect linear-layer signals revision by revision and publish on completion.

    A direction is published only when every rank has submitted its fixed-width
    statistics row for the open revision, every retry is idempotent, and the
    broadcast copies agree within tolerance.  A partial round never publishes.
    """

    def __init__(self, topology, shape, *, revision=0, damping):
        if not isinstance(shape, LinearShape):
            raise ValueError('rounds need a linear shape')
        if type(revision) is not int or revision < 0:
            raise ValueError('initial revision must be a nonnegative integer')
        self._topology, self._shape = topology, shape
        self._damping = _positive_damping(damping)
        self._revision = revision
        self._pending = {}
        self._latest = None

    @property
    def revision(self):
        return self._revision

    @property
    def latest(self):
        return self._latest

    @property
    def damping(self):
        return self._damping

    @property
    def missing(self):
        return tuple(rank for rank in range(self._topology.ranks) if rank not in self._pending)

    def submit(self, item):
        if (not isinstance(item, LinearContribution) or item.shape != self._shape
                or item.revision != self._revision or item.rank >= self._topology.ranks):
            raise ValueError('contribution outside the open direction round')
        previous = self._pending.get(item.rank)
        if previous is not None and previous != item:
            raise ValueError('conflicting contribution from the same rank')
        self._pending[item.rank] = item

    def publish(self, **options):
        if self.missing:
            raise ValueError('direction round is incomplete')
        ordered = tuple(self._pending[rank] for rank in range(self._topology.ranks))
        result = execute_direction(ordered, self._damping, self._topology, **options)
        if not result.agreement.within_tolerance:
            raise ArithmeticError('broadcast direction copies disagree')
        self._latest = result
        self._revision += 1
        self._pending = {}
        return result
