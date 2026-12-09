"""Sharding-invariant batch normalization on top of the collective reference.

Rows never leave their originating rank.  Only per-channel aggregates travel
over the wire: the rank count and the channel count alone determine the payload
width, so the exchanged byte count is independent of the number of rows in the
batch.

Training statistics use the population variance of all valid rows across the
whole batch.  A shard may carry padding rows beyond its ``examples`` count; those
rows are ignored by every statistic, output and gradient.
"""
from dataclasses import dataclass, replace
from math import fsum, isfinite, sqrt

from .comparison import Agreement, compare
from .packet import Packet
from .payloads import complete_packets
from .plan import plan_for
from .simulation import simulate
from .topology import Topology
from .trace import Trace
from .transfer import transfer_phase
from .wire import Wire

__all__ = [
    'BatchNormConfig', 'BatchNormReference', 'BatchNormResult', 'BatchNormRounds',
    'BatchNormShard', 'BatchStats', 'RunningStatistics', 'batch_norm',
    'batch_norm_reference', 'batch_normalize', 'batch_statistics', 'batchnorm',
    'centralized_batch_norm', 'normalize_batch', 'reference_batch_norm',
]


def _rows(values, label):
    try:
        rows = tuple(tuple(value for value in row) for row in values)
    except TypeError:
        raise ValueError(f'{label} must be rows of channel values') from None
    converted = []
    for row in rows:
        floats = tuple(map(float, row))
        if not floats or not all(map(isfinite, floats)):
            raise ValueError(f'{label} rows need finite channel values')
        if converted and len(floats) != len(converted[0]):
            raise ValueError(f'{label} rows have inconsistent channel counts')
        converted.append(floats)
    return tuple(converted)


def _vector(values, label):
    try:
        floats = tuple(map(float, values))
    except TypeError:
        raise ValueError(f'{label} must be a sequence of floats') from None
    if not floats or not all(map(isfinite, floats)):
        raise ValueError(f'{label} needs finite per-channel values')
    return floats


@dataclass(frozen=True, slots=True)
class BatchNormShard:
    """The rows owned by one rank, plus their output gradients when training.

    Only the first ``examples`` activation rows are valid training rows; any
    trailing rows are padding.  ``output_gradients`` has the same shape as
    ``activations`` and is required for a backward pass.
    """

    rank: int
    examples: int
    activations: tuple
    output_gradients: tuple | None = None
    revision: int | None = None

    def __post_init__(self):
        if type(self.rank) is not int or self.rank < 0:
            raise ValueError('shard rank must be a nonnegative integer')
        if type(self.examples) is not int or not 0 <= self.examples <= 2**53:
            raise ValueError('shard example count must be a valid integer')
        if self.revision is not None and (type(self.revision) is not int or self.revision < 0):
            raise ValueError('shard revision must be a nonnegative integer')
        activations = _rows(self.activations, 'activations')
        if len(activations) < self.examples:
            raise ValueError('shard has fewer activation rows than valid examples')
        gradients = None
        if self.output_gradients is not None:
            gradients = _rows(self.output_gradients, 'output gradients')
            if len(gradients) != len(activations):
                raise ValueError('output gradients must match the activation rows')
        object.__setattr__(self, 'activations', activations)
        object.__setattr__(self, 'output_gradients', gradients)

    @property
    def channels(self):
        if self.activations:
            return len(self.activations[0])
        if self.output_gradients:
            return len(self.output_gradients[0])
        return 0

    def valid_activations(self):
        return self.activations[:self.examples]

    def valid_gradients(self):
        if self.output_gradients is None:
            raise ValueError('shard has no output gradients')
        return self.output_gradients[:self.examples]


@dataclass(frozen=True, slots=True)
class BatchStats:
    """Full-batch, per-channel statistics over the valid rows."""

    count: int
    mean: tuple
    variance: tuple

    def __post_init__(self):
        mean = tuple(map(float, self.mean))
        variance = tuple(map(float, self.variance))
        if (type(self.count) is not int or self.count < 1 or not mean
                or len(mean) != len(variance) or not all(map(isfinite, mean))
                or not all(map(isfinite, variance)) or any(v < 0 for v in variance)):
            raise ValueError('batch statistics need a positive count, finite means and variances')
        object.__setattr__(self, 'mean', mean)
        object.__setattr__(self, 'variance', variance)

    @property
    def channels(self):
        return len(self.mean)

    def inv_std(self, eps):
        if type(eps) not in (int, float) or not isfinite(eps) or eps <= 0:
            raise ValueError('eps must be a finite positive number')
        return tuple(1 / sqrt(value + eps) for value in self.variance)


@dataclass(frozen=True, slots=True)
class BatchNormReference:
    """Centralized batch normalization computed from all rows at once."""

    revision: int
    channels: int
    examples: int
    stats: BatchStats
    outputs: tuple
    input_gradients: tuple | None
    scale_gradients: tuple | None
    bias_gradients: tuple | None


@dataclass(frozen=True, slots=True)
class BatchNormResult:
    revision: int
    channels: int
    algorithm: str
    outputs: tuple
    input_gradients: tuple | None
    scale_gradients: tuple | None
    bias_gradients: tuple | None
    stats: BatchStats
    examples: int
    agreement: Agreement
    trace: Trace

    @property
    def communication_bytes(self):
        return self.trace.bytes_on_links

    def output(self, rank):
        if type(rank) is not int or not 0 <= rank < len(self.outputs):
            raise IndexError('rank outside batch norm result')
        return self.outputs[rank]

    def input_gradient(self, rank):
        if self.input_gradients is None:
            raise ValueError('batch norm result has no backward pass')
        if type(rank) is not int or not 0 <= rank < len(self.input_gradients):
            raise IndexError('rank outside batch norm result')
        return self.input_gradients[rank]


def _ordered_shards(shards, ranks, revision):
    if type(ranks) is not int or ranks < 1:
        raise ValueError('batch norm needs a positive rank count')
    shards = tuple(shards)
    if not all(isinstance(item, BatchNormShard) for item in shards):
        raise ValueError('batch norm inputs must be BatchNormShard instances')
    if len(shards) != ranks or {item.rank for item in shards} != set(range(ranks)):
        raise ValueError('batch norm needs exactly one shard per rank')
    seen = {item.revision for item in shards if item.revision is not None}
    if revision is not None:
        if type(revision) is not int or revision < 0:
            raise ValueError('revision must be a nonnegative integer')
        if seen - {revision}:
            raise ValueError('mixed revision or tensor schema')
        effective = revision
    else:
        if len(seen) > 1:
            raise ValueError('mixed revision or tensor schema')
        effective = next(iter(seen), 0)
    ordered = tuple(sorted(shards, key=lambda item: item.rank))
    if not sum(item.examples for item in ordered):
        raise ValueError('batch norm needs at least one valid row')
    return ordered, effective


def _channels(gamma, beta, ordered):
    gamma = _vector(gamma, 'scale')
    beta = _vector(beta, 'bias')
    if len(gamma) != len(beta):
        raise ValueError('scale and bias must have the same channel count')
    channels = len(gamma)
    for item in ordered:
        if item.channels and item.channels != channels:
            raise ValueError('shard channel count does not match scale and bias')
    return gamma, beta, channels


def _local_stats(item, channels):
    rows = item.valid_activations()
    count = len(rows)
    if not count:
        return count, tuple(0.0 for _ in range(channels)), tuple(0.0 for _ in range(channels))
    means = tuple(fsum(row[channel] for row in rows) / count for channel in range(channels))
    spread = tuple(fsum((row[channel] - means[channel]) ** 2 for row in rows)
                   for channel in range(channels))
    return count, means, spread


def _sum_collective(values, topology, algorithm, wire):
    ranks = topology.ranks
    width = len(values[0])
    if width < 1 or any(len(row) != width for row in values):
        raise ValueError('collective payloads must share a positive width')
    plan = plan_for(algorithm, ranks, width)
    trace = simulate(plan, topology, wire=wire)
    state = [[Packet(tuple(values[rank][chunk.start:chunk.stop]), frozenset((rank,)))
              for chunk in plan.chunks] for rank in range(ranks)]
    for phase in plan.phases:
        transfer_phase(state, phase)
    return complete_packets(plan, state)[0], trace


def _central_stats(ordered, channels):
    rows = [row for item in ordered for row in item.valid_activations()]
    count = len(rows)
    if not count:
        raise ValueError('batch norm needs at least one valid row')
    means = tuple(fsum(row[channel] for row in rows) / count for channel in range(channels))
    variances = tuple(fsum((row[channel] - means[channel]) ** 2 for row in rows) / count
                      for channel in range(channels))
    return BatchStats(count, means, variances)


def _forward(item, stats, inv_std, gamma, beta, channels):
    outputs = []
    normalized = []
    valid = item.examples
    for index, row in enumerate(item.activations):
        if index >= valid:
            outputs.append(tuple(0.0 for _ in range(channels)))
            continue
        xhat = tuple((row[channel] - stats.mean[channel]) * inv_std[channel]
                     for channel in range(channels))
        normalized.append(xhat)
        outputs.append(tuple(xhat[channel] * gamma[channel] + beta[channel]
                             for channel in range(channels)))
    return tuple(outputs), normalized


def _backward(item, normalized, inv_std, gamma, total, bias_gradients, scale_gradients, channels):
    gradients = []
    valid = item.examples
    for index, row in enumerate(item.activations):
        if index >= valid:
            gradients.append(tuple(0.0 for _ in range(channels)))
            continue
        dy = item.output_gradients[index]
        xhat = normalized[index]
        gradients.append(tuple(
            inv_std[channel] * gamma[channel]
            * (dy[channel] - bias_gradients[channel] / total - xhat[channel] * scale_gradients[channel] / total)
            for channel in range(channels)))
    return tuple(gradients)


def _flat(rows):
    return tuple(value for row in rows for value in row)


def _agreement(actual, expected, *, atol, rtol):
    if min(atol, rtol) < 0 or not isfinite(atol) or not isfinite(rtol):
        raise ValueError('tolerances must be finite and nonnegative')
    if len(actual) != len(expected):
        raise ValueError('agreement needs matching output counts')
    errors = []
    agrees = True
    for left, right in zip(actual, expected, strict=True):
        if len(left) != len(right):
            raise ValueError('agreement needs matching output widths')
        row = compare((left,), right, atol=atol, rtol=rtol)
        errors.append(row.max_absolute_error)
        agrees &= row.within_tolerance
    return Agreement(max(errors, default=0.0), agrees)


def batch_norm(shards, gamma, beta, topology, *, algorithm='ring', eps=1e-5, revision=None,
               wire=Wire(), atol=1e-12, rtol=1e-10):
    """Distributed batch normalization whose per-rank results match a single batch.

    Statistics, local outputs and input gradients, and the full-batch scale and
    bias gradients are returned.  Only per-channel aggregates are exchanged, so
    the byte count on the wire is fixed by the channel count and rank count.
    """
    if not isinstance(topology, Topology):
        raise ValueError('batch norm needs a Topology')
    ordered, effective = _ordered_shards(shards, topology.ranks, revision)
    gamma, beta, channels = _channels(gamma, beta, ordered)
    total = sum(item.examples for item in ordered)
    locals_stats = [_local_stats(item, channels) for item in ordered]
    traces = []

    mean_payloads = [[float(count)] + [count * value for value in means]
                     for count, means, _ in locals_stats]
    mean_sums, mean_trace = _sum_collective(mean_payloads, topology, algorithm, wire)
    traces.append(mean_trace)
    means = tuple(mean_sums[channel + 1] / total for channel in range(channels))

    spread_payloads = []
    for count, local_mean, local_spread in locals_stats:
        spread_payloads.append([local_spread[channel] + count * (local_mean[channel] - means[channel]) ** 2
                                for channel in range(channels)])
    spread_sums, spread_trace = _sum_collective(spread_payloads, topology, algorithm, wire)
    traces.append(spread_trace)
    variances = tuple(spread_sums[channel] / total for channel in range(channels))
    stats = BatchStats(total, means, variances)
    inv_std = stats.inv_std(eps)

    outputs = []
    normalized = []
    for item in ordered:
        rows, xhats = _forward(item, stats, inv_std, gamma, beta, channels)
        outputs.append(rows)
        normalized.append(xhats)

    have_gradients = [item.output_gradients is not None for item in ordered]
    if any(have_gradients) and not all(have_gradients):
        raise ValueError('either every shard or no shard supplies output gradients')
    if all(have_gradients):
        partials = []
        for item in ordered:
            xhats = normalized[item.rank]
            bias_partial = tuple(fsum(dy[channel] for dy in item.valid_gradients())
                                 for channel in range(channels))
            scale_partial = tuple(fsum(item.valid_gradients()[index][channel]
                                       * xhats[index][channel]
                                       for index in range(item.examples))
                                  for channel in range(channels))
            partials.append(list(bias_partial) + list(scale_partial))
        gradient_sums, gradient_trace = _sum_collective(partials, topology, algorithm, wire)
        traces.append(gradient_trace)
        bias_gradients = tuple(gradient_sums[channel] for channel in range(channels))
        scale_gradients = tuple(gradient_sums[channels + channel] for channel in range(channels))
        input_gradients = tuple(_backward(item, normalized[item.rank], inv_std, gamma, total,
                                          bias_gradients, scale_gradients, channels)
                                for item in ordered)
    else:
        bias_gradients = scale_gradients = input_gradients = None

    trusted = batch_norm_reference(ordered, gamma, beta, eps=eps, revision=effective)
    actual = [_flat(rows) for rows in outputs]
    expected = [_flat(rows) for rows in trusted.outputs]
    if input_gradients is not None:
        actual.extend(_flat(rows) for rows in input_gradients)
        expected.extend(_flat(rows) for rows in trusted.input_gradients)
        actual.append(tuple(scale_gradients))
        expected.append(tuple(trusted.scale_gradients))
        actual.append(tuple(bias_gradients))
        expected.append(tuple(trusted.bias_gradients))
    agreement = _agreement(actual, expected, atol=atol, rtol=rtol)
    trace = Trace(tuple(phase for piece in traces for phase in piece.phases))
    return BatchNormResult(effective, channels, algorithm, tuple(outputs), input_gradients,
                           scale_gradients, bias_gradients, stats, total, agreement, trace)


def batch_norm_reference(shards, gamma, beta, *, eps=1e-5, revision=None):
    """Centralized batch normalization over the rows of all shards at once."""
    shards = tuple(shards)
    ordered, effective = _ordered_shards(shards, len(shards), revision)
    gamma, beta, channels = _channels(gamma, beta, ordered)
    stats = _central_stats(ordered, channels)
    inv_std = stats.inv_std(eps)
    outputs = []
    normalized = []
    for item in ordered:
        rows, xhats = _forward(item, stats, inv_std, gamma, beta, channels)
        outputs.append(rows)
        normalized.append(xhats)
    have_gradients = [item.output_gradients is not None for item in ordered]
    if any(have_gradients) and not all(have_gradients):
        raise ValueError('either every shard or no shard supplies output gradients')
    if all(have_gradients):
        bias_gradients = tuple(fsum(row[channel] for item in ordered
                                    for row in item.valid_gradients())
                               for channel in range(channels))
        scale_gradients = tuple(fsum(item.valid_gradients()[index][channel]
                                     * normalized[item.rank][index][channel]
                                     for item in ordered for index in range(item.examples))
                                for channel in range(channels))
        input_gradients = tuple(_backward(item, normalized[item.rank], inv_std, gamma, stats.count,
                                          bias_gradients, scale_gradients, channels)
                                for item in ordered)
    else:
        bias_gradients = scale_gradients = input_gradients = None
    return BatchNormReference(effective, channels, stats.count, stats, tuple(outputs),
                              input_gradients, scale_gradients, bias_gradients)


def batch_statistics(shards, *, revision=None):
    """Full-batch per-channel statistics without needing a topology."""
    shards = tuple(shards)
    ordered, _ = _ordered_shards(shards, len(shards), revision)
    channels = max((item.channels for item in ordered), default=0)
    if not channels:
        raise ValueError('batch statistics need at least one channel')
    for item in ordered:
        if item.channels and item.channels != channels:
            raise ValueError('shards disagree on the channel count')
    return _central_stats(ordered, channels)


@dataclass(frozen=True, slots=True)
class BatchNormConfig:
    channels: int
    eps: float = 1e-5
    momentum: float = 0.1
    algorithm: str = 'ring'
    atol: float = 1e-12
    rtol: float = 1e-10

    def __post_init__(self):
        if type(self.channels) is not int or self.channels < 1:
            raise ValueError('batch norm config needs a positive channel count')
        if type(self.eps) not in (int, float) or not isfinite(self.eps) or self.eps <= 0:
            raise ValueError('eps must be a finite positive number')
        if type(self.momentum) not in (int, float) or not isfinite(self.momentum) or not 0 <= self.momentum <= 1:
            raise ValueError('momentum must be between zero and one')
        if type(self.atol) not in (int, float) or type(self.rtol) not in (int, float):
            raise ValueError('tolerances must be numbers')
        if not isfinite(self.atol) or not isfinite(self.rtol) or self.atol < 0 or self.rtol < 0:
            raise ValueError('tolerances must be finite and nonnegative')
        if not isinstance(self.algorithm, str) or not self.algorithm:
            raise ValueError('algorithm must be a nonempty name')


class RunningStatistics:
    """Sliding statistics used for inference.

    The first committed batch initializes the statistics; later batches move
    them by the configured momentum.  A batch may be applied at most once: an
    ``observe`` call for an already applied revision is ignored.
    """

    def __init__(self, channels, *, momentum=0.1, mean=None, variance=None, tracked=0,
                 applied_revision=None):
        if type(channels) is not int or channels < 1:
            raise ValueError('running statistics need a positive channel count')
        if type(momentum) not in (int, float) or not isfinite(momentum) or not 0 <= momentum <= 1:
            raise ValueError('momentum must be between zero and one')
        if type(tracked) is not int or tracked < 0:
            raise ValueError('tracked batch count must be a nonnegative integer')
        if applied_revision is not None and (type(applied_revision) is not int or applied_revision < 0):
            raise ValueError('applied revision must be a nonnegative integer')
        zeros = tuple(0.0 for _ in range(channels))
        self.channels = channels
        self.momentum = float(momentum)
        self.mean = tuple(map(float, zeros if mean is None else mean))
        self.variance = tuple(map(float, zeros if variance is None else variance))
        if len(self.mean) != channels or len(self.variance) != channels:
            raise ValueError('running statistics do not match the channel count')
        if not all(map(isfinite, self.mean)) or not all(map(isfinite, self.variance)):
            raise ValueError('running statistics must be finite')
        if any(value < 0 for value in self.variance):
            raise ValueError('running variance must be nonnegative')
        self.tracked = tracked
        self.applied_revision = applied_revision

    def observe(self, stats, *, revision, momentum=None):
        if not isinstance(stats, BatchStats) or stats.channels != self.channels:
            raise ValueError('batch statistics do not match running statistics')
        if type(revision) is not int or revision < 0:
            raise ValueError('revision must be a nonnegative integer')
        if self.applied_revision is not None and revision <= self.applied_revision:
            return False
        rate = self.momentum if momentum is None else momentum
        if type(rate) not in (int, float) or not isfinite(rate) or not 0 <= rate <= 1:
            raise ValueError('momentum must be between zero and one')
        if self.applied_revision is None:
            self.mean = tuple(stats.mean)
            self.variance = tuple(stats.variance)
        else:
            move = float(rate)
            self.mean = tuple((1 - move) * old + move * new for old, new in zip(self.mean, stats.mean))
            self.variance = tuple((1 - move) * old + move * new
                                  for old, new in zip(self.variance, stats.variance))
        self.tracked += 1
        self.applied_revision = revision
        return True


class BatchNormRounds:
    """Collect one backward round and apply its batch statistics once.

    A round publishes only when every rank submitted and the distributed result
    agrees with the centralized reference.  The running statistics are updated
    exactly once for a successful commit, and not at all for a failed one.
    """

    def __init__(self, topology, config, gamma, beta, *, revision=0, running=None, wire=Wire()):
        if not isinstance(topology, Topology):
            raise ValueError('batch norm rounds need a Topology')
        if not isinstance(config, BatchNormConfig):
            raise ValueError('batch norm rounds need a BatchNormConfig')
        if type(revision) is not int or revision < 0:
            raise ValueError('initial revision must be a nonnegative integer')
        gamma = _vector(gamma, 'scale')
        beta = _vector(beta, 'bias')
        if len(gamma) != config.channels or len(beta) != config.channels:
            raise ValueError('scale and bias must match the configured channel count')
        self._topology = topology
        self._config = config
        self._gamma = gamma
        self._beta = beta
        self._revision = revision
        self._wire = wire
        self._pending = {}
        self._latest = None
        self._running = running if running is not None else RunningStatistics(config.channels,
                                                                             momentum=config.momentum)
        if self._running.channels != config.channels:
            raise ValueError('running statistics do not match the configured channel count')

    @property
    def revision(self):
        return self._revision

    @property
    def latest(self):
        return self._latest

    @property
    def running(self):
        return self._running

    @property
    def missing(self):
        return tuple(rank for rank in range(self._topology.ranks) if rank not in self._pending)

    def submit(self, item):
        if not isinstance(item, BatchNormShard):
            raise ValueError('batch norm rounds accept BatchNormShard inputs')
        if item.rank >= self._topology.ranks:
            raise ValueError('shard outside the collective')
        if item.revision is not None and item.revision != self._revision:
            raise ValueError('contribution outside the open round')
        if item.channels and item.channels != self._config.channels:
            raise ValueError('shard channel count does not match the configuration')
        if item.revision is None:
            item = replace(item, revision=self._revision)
        previous = self._pending.get(item.rank)
        if previous is not None and previous != item:
            raise ValueError('conflicting contribution from the same rank')
        self._pending[item.rank] = item

    def publish(self, **options):
        return self.commit(**options)

    def commit(self, **options):
        if self.missing:
            raise ValueError('round is incomplete')
        shards = tuple(self._pending[rank] for rank in range(self._topology.ranks))
        if any(item.output_gradients is None for item in shards):
            raise ValueError('a backward commit needs output gradients from every rank')
        algorithm = options.pop('algorithm', self._config.algorithm)
        eps = options.pop('eps', self._config.eps)
        atol = options.pop('atol', self._config.atol)
        rtol = options.pop('rtol', self._config.rtol)
        if options:
            raise ValueError('unknown batch norm round options')
        result = batch_norm(shards, self._gamma, self._beta, self._topology, algorithm=algorithm,
                            eps=eps, revision=self._revision, wire=self._wire, atol=atol, rtol=rtol)
        if not result.agreement.within_tolerance:
            raise ArithmeticError('collective exceeds numerical tolerance')
        self._running.observe(result.stats, revision=self._revision,
                              momentum=self._config.momentum)
        self._latest = result
        self._revision += 1
        self._pending = {}
        return result


batchnorm = batch_norm
batch_normalize = batch_norm
normalize_batch = batch_norm
reference_batch_norm = batch_norm_reference
centralized_batch_norm = batch_norm_reference
