"""Sharded Sparsemax loss and gradient round.

The class scores of one sample may be scattered across several workers while
an ordinary reduction only merges gradients that were already computed.  This
module opens a round whose valid samples are chosen by the caller and whose
class ownership plan tells every worker which global classes it provides.

Only when every selected sample has one finite score for every class in the
partition and the labels are valid does :meth:`SparsemaxRound.publish` run.
The published loss is the equal-weight mean over the valid samples and the
score gradients are addressed back to the owning worker by original sample id
and global class id.

Communication shape
-------------------
Raw scores never leave a worker.  The coordinator only exchanges per-sample
scalar summaries with each worker:

``bounds-reply``               2N entries (local min/max per sample)
``probe`` / ``probe-reply``    N / 2N entries (candidate threshold; count, sum)
``threshold-polish`` /
  ``support-reply``            N / 2N entries (fixed-point threshold polish)
``final-threshold``            N entries (the global Sparsemax threshold)
``stats-reply``                5N entries (probability mass, score square mass,
                               label-class probability and score, support count)

Thus, with N valid samples and W workers fixed, the largest single cross-worker
message has O(N) entries and its size is independent of the class count K.
Each worker combines the published threshold with its own raw scores to
materialize its class gradients locally; per-class gradient arrays never cross
the wire.  The protocol is invariant to class permutation and to moving classes
between workers because every reduction is over order-free aggregates and
gradients are re-indexed by the original global class ids.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from math import fsum, isfinite

from .wire import Wire

COORDINATOR = -1
DEFAULT_BISECT_ITERATIONS = 64
DEFAULT_REFINE_ITERATIONS = 4

_LOSS_KINDS = {
    'squared': 'squared',
    'mse': 'squared',
    'projection': 'squared',
    'fy': 'fy',
    'fenchel': 'fy',
    'fenchel-young': 'fy',
    'paper': 'paper',
    'formula': 'paper',
}


class SparsemaxRoundError(ValueError):
    """A Sparsemax round input is incomplete or inconsistent."""


def _finite_float(value, what):
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise SparsemaxRoundError(f'{what} must be numeric') from exc
    if not isfinite(result):
        raise SparsemaxRoundError(f'{what} must be finite')
    return result


def _coerce_row_values(row, expected_width, what):
    if isinstance(row, (int, float)) and not isinstance(row, bool):
        if expected_width != 1:
            raise SparsemaxRoundError(f'{what}: expected {expected_width} scores, got a scalar')
        return (_finite_float(row, what),)
    try:
        values = tuple(_finite_float(value, what) for value in row)
    except TypeError as exc:
        raise SparsemaxRoundError(f'{what} must be a sequence of class scores') from exc
    if len(values) != expected_width:
        raise SparsemaxRoundError(
            f'{what}: expected {expected_width} class scores, got {len(values)}')
    return values


def _midpoint(low, high):
    # Halve first so extreme opposite-sign brackets cannot overflow.
    return low * 0.5 + high * 0.5


def sparsemax_parts(scores):
    """Return ``(threshold, support_indices, probabilities)`` for one row.

    The canonical descending top-k scan uses the strict test
    ``z_(k) > (sum_{i<=k} z_(i) - 1) / k``, so classes sitting exactly on the
    threshold receive zero probability.  Tie ordering is broken by original
    index, which leaves the threshold and probabilities invariant to input
    permutation.
    """
    z = tuple(_finite_float(value, 'score') for value in scores)
    if not z:
        raise ValueError('sparsemax needs at least one class score')
    k_total = len(z)
    order = sorted(range(k_total), key=lambda c: (-z[c], c))
    prefix = 0.0
    k_star = 0
    threshold = 0.0
    for k, class_index in enumerate(order, start=1):
        prefix += z[class_index]
        candidate = (prefix - 1.0) / k
        if z[class_index] > candidate:
            k_star = k
            threshold = candidate
        else:
            break
    support = tuple(order[:k_star])
    probabilities = tuple(max(z[c] - threshold, 0.0) for c in range(k_total))
    return threshold, support, probabilities


def sparsemax(scores):
    """Canonical Sparsemax projection of a single score vector."""
    return sparsemax_parts(scores)[2]


def sparsemax_threshold(scores):
    """Global simplex threshold ``tau`` of the Sparsemax projection."""
    return sparsemax_parts(scores)[0]


def sparsemax_support(scores):
    """Indices of classes with strictly positive Sparsemax probability."""
    return sparsemax_parts(scores)[1]


def _row_losses(z, p, threshold, target):
    k_total = len(z)
    if type(target) is not int or isinstance(target, bool) or not 0 <= target < k_total:
        raise ValueError('label must be an integer class index inside the score row')
    p_square_mass = fsum(value * value for value in p)
    z_square_mass = fsum(value * value for value in z)
    squared = 0.5 * (p_square_mass + 1.0 - 2.0 * p[target])
    fenchel_young = 0.5 + 0.5 * p_square_mass + threshold - z[target]
    paper = -z[target] + 0.5 * z_square_mass - 0.5 * p_square_mass
    return squared, fenchel_young, paper


def sparsemax_loss(scores, target, *, kind='squared'):
    """Scalar Sparsemax loss for one sample and integer class label."""
    z = tuple(_finite_float(value, 'score') for value in scores)
    threshold, _support, p = sparsemax_parts(z)
    squared, fy, paper = _row_losses(z, p, threshold, target)
    selected = _LOSS_KINDS.get(kind)
    if selected is None:
        raise ValueError(f'unknown sparsemax loss kind: {kind!r}')
    return {'squared': squared, 'fy': fy, 'paper': paper}[selected]


def sparsemax_gradient(scores, target):
    """Canonical Sparsemax score gradient ``sparsemax(z) - onehot(y)``.

    This is the Fenchel-Young gradient of the Sparsemax loss and the routed
    gradient convention used by :class:`SparsemaxRound`.
    """
    _threshold, _support, p = sparsemax_parts(scores)
    if type(target) is not int or isinstance(target, bool) or not 0 <= target < len(p):
        raise ValueError('label must be an integer class index inside the score row')
    return tuple(p[c] - (1.0 if c == target else 0.0) for c in range(len(p)))


def sparsemax_backward(scores, upstream):
    """Vector-Jacobian product of the Sparsemax projection.

    On the active support the Jacobian is the centering projector
    ``I - (1/k) * 1 1^T``; inactive coordinates are locally constant.
    This gives the exact derivative of the squared-projection loss when
    ``upstream`` is ``sparsemax(z) - onehot(y)``.
    """
    z = tuple(_finite_float(value, 'score') for value in scores)
    upstream = tuple(_finite_float(value, 'upstream gradient') for value in upstream)
    if len(upstream) != len(z):
        raise ValueError('upstream width does not match scores')
    _threshold, support, _p = sparsemax_parts(z)
    k = len(support)
    centered = tuple(upstream[c] for c in support)
    mean = fsum(centered) / k if k else 0.0
    result = [0.0] * len(z)
    for c in support:
        result[c] = upstream[c] - mean
    return tuple(result)


@dataclass(frozen=True, slots=True)
class SparsemaxOutcome:
    """Loss value, probabilities and gradients for one centralized row."""
    probabilities: tuple[float, ...]
    threshold: float
    support: tuple[int, ...]
    squared_loss: float
    fy_loss: float
    paper_loss: float
    gradient: tuple[float, ...]
    jacobian_gradient: tuple[float, ...]

    @property
    def loss(self):
        return self.squared_loss


def sparsemax_loss_and_gradient(scores, target, *, kind='squared'):
    """Compute the full centralized Sparsemax outcome for one sample."""
    z = tuple(_finite_float(value, 'score') for value in scores)
    threshold, support, p = sparsemax_parts(z)
    squared, fy, paper = _row_losses(z, p, threshold, target)
    gradient = tuple(p[c] - (1.0 if c == target else 0.0) for c in range(len(p)))
    jacobian_gradient = sparsemax_backward(z, gradient)
    outcome = SparsemaxOutcome(p, threshold, support, squared, fy, paper, gradient, jacobian_gradient)
    if kind not in _LOSS_KINDS:
        raise ValueError(f'unknown sparsemax loss kind: {kind!r}')
    return outcome


@dataclass(frozen=True, slots=True)
class SparsemaxBatch:
    """Centralized reference result over a complete ``N x K`` batch."""
    loss: float
    kind: str
    per_sample_loss: tuple[float, ...]
    gradients: tuple[tuple[float, ...], ...]
    jacobian_gradients: tuple[tuple[float, ...], ...]
    probabilities: tuple[tuple[float, ...], ...]
    thresholds: tuple[float, ...]
    support_sizes: tuple[int, ...]
    squared_loss: float
    fy_loss: float
    paper_loss: float


def centralized_sparsemax(scores, labels, *, kind='squared'):
    """Single-process oracle: whole batch in global class order.

    ``scores`` is a sequence of N rows, each with K class scores in the same
    global class order; ``labels`` is a sequence of N integer class labels.
    The published loss is the equal-weight mean over the N samples.
    """
    rows = tuple(scores)
    targets = tuple(labels)
    if not rows:
        raise ValueError('a Sparsemax batch needs at least one sample')
    if len(targets) != len(rows):
        raise ValueError('one label per sample is required')
    normalized_kind = _LOSS_KINDS.get(kind)
    if normalized_kind is None:
        raise ValueError(f'unknown sparsemax loss kind: {kind!r}')
    per_sample = []
    gradients = []
    jacobian_gradients = []
    probabilities = []
    thresholds = []
    support_sizes = []
    squared_terms = []
    fy_terms = []
    paper_terms = []
    for row, target in zip(rows, targets, strict=True):
        outcome = sparsemax_loss_and_gradient(row, target)
        per_sample.append({'squared': outcome.squared_loss,
                           'fy': outcome.fy_loss,
                           'paper': outcome.paper_loss}[normalized_kind])
        gradients.append(outcome.gradient)
        jacobian_gradients.append(outcome.jacobian_gradient)
        probabilities.append(outcome.probabilities)
        thresholds.append(outcome.threshold)
        support_sizes.append(len(outcome.support))
        squared_terms.append(outcome.squared_loss)
        fy_terms.append(outcome.fy_loss)
        paper_terms.append(outcome.paper_loss)
    count = len(rows)
    return SparsemaxBatch(
        loss=fsum(per_sample) / count,
        kind=normalized_kind,
        per_sample_loss=tuple(per_sample),
        gradients=tuple(gradients),
        jacobian_gradients=tuple(jacobian_gradients),
        probabilities=tuple(probabilities),
        thresholds=tuple(thresholds),
        support_sizes=tuple(support_sizes),
        squared_loss=fsum(squared_terms) / count,
        fy_loss=fsum(fy_terms) / count,
        paper_loss=fsum(paper_terms) / count,
    )


# Descriptive alias matching the repository's ``reference`` naming.
sparsemax_reference = centralized_sparsemax


class Sparsemax:
    """Callable centralized Sparsemax projection (``Sparsemax()(z)``)."""

    def __init__(self, dim=-1):
        if type(dim) is not int or dim not in (-1, 0):
            raise ValueError('Sparsemax dim must be -1 (last axis) or 0')
        self.dim = dim

    def __call__(self, scores):
        return sparsemax(scores)


class SparsemaxLoss:
    """Callable Sparsemax loss for one row or an aligned batch."""

    def __init__(self, kind='squared', reduction='mean'):
        if _LOSS_KINDS.get(kind) is None:
            raise ValueError(f'unknown sparsemax loss kind: {kind!r}')
        if reduction not in ('mean', 'sum', 'none'):
            raise ValueError('reduction must be mean, sum or none')
        self.kind = _LOSS_KINDS[kind]
        self.reduction = reduction

    def __call__(self, scores, targets):
        rows = tuple(scores)
        if rows and isinstance(rows[0], (int, float)):
            return sparsemax_loss(rows, targets, kind=self.kind)
        batch = centralized_sparsemax(rows, targets, kind=self.kind)
        if self.reduction == 'none':
            return batch.per_sample_loss
        if self.reduction == 'sum':
            return fsum(batch.per_sample_loss)
        return batch.loss


@dataclass(frozen=True, slots=True)
class ScoreShard:
    """One worker's submission: rows aligned with the round's sample order."""
    worker: int
    rows: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        if type(self.worker) is not int or self.worker < 0:
            raise SparsemaxRoundError('score shard needs a nonnegative worker id')
        rows = []
        for row in self.rows:
            if isinstance(row, (int, float)) and not isinstance(row, bool):
                rows.append((_finite_float(row, f'worker {self.worker} score'),))
                continue
            try:
                values = tuple(_finite_float(value, f'worker {self.worker} score') for value in row)
            except TypeError as exc:
                raise SparsemaxRoundError('score shard rows must be sequences of class scores') from exc
            if not values:
                raise SparsemaxRoundError('score shard rows must be non-empty class vectors')
            rows.append(values)
        if not rows:
            raise SparsemaxRoundError('score shard needs at least one sample row')
        object.__setattr__(self, 'rows', tuple(rows))


@dataclass(frozen=True, slots=True)
class SparsemaxMessage:
    """One simulated cross-worker message with its scalar payload."""
    phase: str
    sender: int
    receiver: int
    payload: tuple[float, ...]
    kind: str = 'scalar'

    def __post_init__(self):
        object.__setattr__(self, 'payload', tuple(self.payload))

    @property
    def width(self):
        return len(self.payload)

    entries = width

    @property
    def size_bytes(self):
        return self.byte_count()

    def byte_count(self, wire=Wire()):
        return wire.header_bytes + wire.entry_bytes * self.width


@dataclass(frozen=True, slots=True)
class SparsemaxTrace:
    """Ordered message log of a published Sparsemax round."""
    messages: tuple[SparsemaxMessage, ...]
    wire: Wire = Wire()

    @property
    def widths(self):
        return tuple(message.width for message in self.messages)

    @property
    def max_width(self):
        return max(self.widths, default=0)

    @property
    def phases(self):
        seen = []
        for message in self.messages:
            if message.phase not in seen:
                seen.append(message.phase)
        return tuple(seen)

    def messages_for(self, phase):
        return tuple(message for message in self.messages if message.phase == phase)

    @property
    def total_bytes(self):
        return fsum(message.byte_count(self.wire) for message in self.messages)


@dataclass(frozen=True, slots=True)
class SparsemaxGradientShards:
    """Gradients and probabilities routed per worker, sample and class."""
    sample_ids: tuple
    class_shards: tuple[tuple[int, ...], ...]
    probabilities: tuple[tuple[tuple[float, ...], ...], ...]
    gradients: tuple[tuple[tuple[float, ...], ...], ...]

    @property
    def worker_count(self):
        return len(self.class_shards)

    def __getitem__(self, worker):
        """Raw nested rows ``gradients[worker][sample_position][class_position]``."""
        return self.gradients[worker]

    def for_worker(self, worker):
        """Return the N rows for one worker, each aligned with its classes."""
        if type(worker) is not int or not 0 <= worker < self.worker_count:
            raise IndexError('worker outside Sparsemax round')
        return self.gradients[worker]

    def probability_for_worker(self, worker):
        if type(worker) is not int or not 0 <= worker < self.worker_count:
            raise IndexError('worker outside Sparsemax round')
        return self.probabilities[worker]

    def at(self, worker, sample_id, class_id):
        """Gradient for ``(original sample id, global class id)`` at a worker."""
        if type(worker) is not int or not 0 <= worker < self.worker_count:
            raise IndexError('worker outside Sparsemax round')
        try:
            sample_position = self.sample_ids.index(sample_id)
        except ValueError as exc:
            raise KeyError(f'unknown valid sample id: {sample_id!r}') from exc
        classes = self.class_shards[worker]
        try:
            class_position = classes.index(class_id)
        except ValueError as exc:
            raise KeyError(f'worker {worker} does not own class {class_id!r}') from exc
        return self.gradients[worker][sample_position][class_position]

    def row_for_sample(self, sample_id):
        """Global-order gradient row reconstructed from all worker shards."""
        position = self.sample_ids.index(sample_id)
        class_count = max(max(shard, default=-1) for shard in self.class_shards) + 1
        row = [0.0] * class_count
        for worker, classes in enumerate(self.class_shards):
            for class_position, class_id in enumerate(classes):
                row[class_id] = self.gradients[worker][position][class_position]
        return tuple(row)

    def global_rows(self):
        """All N gradient rows in global class order (centralized shape)."""
        return tuple(self.row_for_sample(sample_id) for sample_id in self.sample_ids)

    def global_probabilities(self):
        class_count = max(max(shard, default=-1) for shard in self.class_shards) + 1
        rows = []
        for position in range(len(self.sample_ids)):
            row = [0.0] * class_count
            for worker, classes in enumerate(self.class_shards):
                for class_position, class_id in enumerate(classes):
                    row[class_id] = self.probabilities[worker][position][class_position]
            rows.append(tuple(row))
        return tuple(rows)


@dataclass(frozen=True, slots=True)
class SparsemaxResult:
    """Published outcome of a complete Sparsemax round."""
    revision: int
    sample_ids: tuple
    labels: tuple[int, ...]
    class_count: int
    worker_count: int
    kind: str
    loss: float
    per_sample_loss: tuple[float, ...]
    squared_loss: float
    fy_loss: float
    paper_loss: float
    thresholds: tuple[float, ...]
    support_sizes: tuple[int, ...]
    trace: SparsemaxTrace
    shards: SparsemaxGradientShards

    @property
    def gradients(self):
        return self.shards

    @property
    def gradient_shards(self):
        return self.shards

    @property
    def worker_gradients(self):
        """Nested tuple ``[worker][sample_position][local_class_position]``."""
        return self.shards.gradients

    @property
    def grads(self):
        """All sample gradients reconstructed in global class order."""
        return self.shards.global_rows()

    def gradients_for(self, worker):
        return self.shards.for_worker(worker)

    def global_gradients(self):
        return self.shards.global_rows()

    def global_probabilities(self):
        return self.shards.global_probabilities()

    def summary(self):
        return {
            'revision': self.revision,
            'samples': len(self.sample_ids),
            'classes': self.class_count,
            'workers': self.worker_count,
            'kind': self.kind,
            'loss': self.loss,
            'per_sample_loss': list(self.per_sample_loss),
            'squared_loss': self.squared_loss,
            'fy_loss': self.fy_loss,
            'paper_loss': self.paper_loss,
            'thresholds': list(self.thresholds),
            'support_sizes': list(self.support_sizes),
            'messages': len(self.trace.messages),
            'max_message_width': self.trace.max_width,
            'total_bytes': self.trace.total_bytes,
        }


def _normalize_samples(samples):
    ids = tuple(samples)
    if not ids:
        raise SparsemaxRoundError('Sparsemax round needs at least one valid sample')
    if len(set(ids)) != len(ids):
        raise SparsemaxRoundError('valid sample ids must be unique')
    return ids


def _normalize_labels(labels, sample_ids, class_count):
    if isinstance(labels, Mapping):
        missing = [sample_id for sample_id in sample_ids if sample_id not in labels]
        if missing:
            raise SparsemaxRoundError(f'labels missing for valid samples: {missing}')
        sequence = [labels[sample_id] for sample_id in sample_ids]
    else:
        sequence = tuple(labels)
        if len(sequence) != len(sample_ids):
            raise SparsemaxRoundError('labels must align one-to-one with valid samples')
    normalized = []
    for label in sequence:
        if type(label) is not int or isinstance(label, bool) or not 0 <= label < class_count:
            raise SparsemaxRoundError(f'label {label!r} outside the {class_count}-class space')
        normalized.append(label)
    return tuple(normalized)


def _normalize_class_shards(class_shards, workers):
    if isinstance(class_shards, Mapping):
        keys = tuple(class_shards)
        count = workers if workers is not None else len(keys)
        if tuple(sorted(keys)) != tuple(range(count)):
            raise SparsemaxRoundError('class_shards mapping must be keyed by worker ids 0..W-1')
        raw_shards = [tuple(class_shards[worker]) for worker in range(count)]
    else:
        raw_shards = [tuple(shard) for shard in class_shards]
        count = len(raw_shards) if workers is None else workers
        if count != len(raw_shards):
            raise SparsemaxRoundError('worker count does not match class_shards length')
    if type(count) is not int or count < 1:
        raise SparsemaxRoundError('Sparsemax round needs at least one worker')
    normalized = []
    owned = {}
    for worker, shard in enumerate(raw_shards):
        classes = []
        for class_id in shard:
            if type(class_id) is not int or isinstance(class_id, bool) or class_id < 0:
                raise SparsemaxRoundError('class ids must be nonnegative integers')
            if class_id in owned:
                raise SparsemaxRoundError(
                    f'class {class_id} is owned by both worker {owned[class_id]} and worker {worker}')
            owned[class_id] = worker
            classes.append(class_id)
        normalized.append(tuple(classes))
    if not owned:
        raise SparsemaxRoundError('class space is empty')
    class_count = max(owned) + 1
    if set(owned) != set(range(class_count)):
        missing = tuple(sorted(set(range(class_count)) - set(owned)))
        raise SparsemaxRoundError(f'class shards do not form a complete partition; missing {missing}')
    return tuple(normalized), class_count


class SparsemaxRound:
    """Collect sharded class scores for caller-selected samples and publish.

    Parameters
    ----------
    samples:
        Unique original sample ids defining this round's valid batch.
    labels:
        Integer labels aligned with ``samples`` or a mapping sample id -> label.
    class_shards:
        Sequence of per-worker global class id tuples (one per worker), or a
        mapping ``{worker: (class ids, ...)}``.  The shards must partition
        ``range(K)`` exactly; empty worker shards are allowed and still take
        part in the protocol.
    workers:
        Optional explicit worker count (inferred from ``class_shards``).
    kind:
        Published loss convention: ``'squared'`` (``1/2||p-e_y||^2``, the
        default), ``'fy'`` (Fenchel-Young Sparsemax loss) or ``'paper'``
        (``-z_y + 1/2||z||^2 - 1/2||p||^2``).  All three values are always
        returned on the result.
    bisect_iterations / refine_iterations:
        Deterministic threshold-search lengths.
    wire:
        Accounting used for per-message byte sizes.
    """

    def __init__(self, samples=None, labels=None, class_shards=None, *,
                 valid_samples=None, sample_ids=None, targets=None,
                 classes=None, class_plan=None, assignments=None,
                 class_assignment=None, class_assignments=None,
                 workers=None, kind='squared',
                 bisect_iterations=DEFAULT_BISECT_ITERATIONS,
                 refine_iterations=DEFAULT_REFINE_ITERATIONS, wire=Wire(), revision=0):
        if type(revision) is not int or revision < 0:
            raise ValueError('initial revision must be a nonnegative integer')
        if type(bisect_iterations) is not int or bisect_iterations < 0:
            raise ValueError('bisect_iterations must be a nonnegative integer')
        if type(refine_iterations) is not int or refine_iterations < 0:
            raise ValueError('refine_iterations must be a nonnegative integer')
        normalized_kind = _LOSS_KINDS.get(kind)
        if normalized_kind is None:
            raise ValueError(f'unknown sparsemax loss kind: {kind!r}')
        if samples is None:
            samples = valid_samples if valid_samples is not None else sample_ids
        if labels is None:
            labels = targets
        if class_shards is None:
            class_shards = (classes if classes is not None else
                            class_plan if class_plan is not None else
                            assignments if assignments is not None else
                            class_assignment if class_assignment is not None else
                            class_assignments)
        if samples is None or labels is None or class_shards is None:
            raise SparsemaxRoundError('SparsemaxRound needs samples, labels and class_shards')
        self._sample_ids = _normalize_samples(samples)
        self._class_shards, self._class_count = _normalize_class_shards(class_shards, workers)
        self._labels = _normalize_labels(labels, self._sample_ids, self._class_count)
        self._workers = len(self._class_shards)
        self._kind = normalized_kind
        self._bisect_iterations = bisect_iterations
        self._refine_iterations = refine_iterations
        self._wire = wire
        self._revision = revision
        self._submissions = {}
        self._latest = None

    @property
    def sample_ids(self):
        return self._sample_ids

    @property
    def labels(self):
        return self._labels

    @property
    def class_shards(self):
        return self._class_shards

    @property
    def class_count(self):
        return self._class_count

    @property
    def workers(self):
        return self._workers

    @property
    def kind(self):
        return self._kind

    @property
    def revision(self):
        return self._revision

    @property
    def latest(self):
        return self._latest

    @property
    def missing(self):
        return tuple(worker for worker in range(self._workers) if worker not in self._submissions)

    def submit(self, worker, scores=None):
        """Submit one worker's scores.

        ``scores`` may be a mapping ``{sample_id: [scores in shard order]}``
        or a sequence of rows aligned with the round's ``samples`` order.
        A :class:`ScoreShard` may be passed as the first argument.  Repeated
        identical submissions are idempotent; conflicting ones are rejected.
        """
        if isinstance(worker, ScoreShard):
            shard = worker
            worker_id = shard.worker
            scores = shard.rows
        else:
            worker_id = worker
        if type(worker_id) is not int or isinstance(worker_id, bool) or not 0 <= worker_id < self._workers:
            raise SparsemaxRoundError(f'worker {worker_id!r} outside the round')
        classes = self._class_shards[worker_id]
        expected_width = len(classes)
        if isinstance(scores, Mapping):
            unknown = tuple(key for key in scores if key not in self._sample_ids)
            if unknown:
                raise SparsemaxRoundError(f'worker {worker_id} submitted unknown samples {unknown}')
            rows = []
            for sample_id in self._sample_ids:
                if sample_id not in scores:
                    raise SparsemaxRoundError(f'worker {worker_id} missing scores for sample {sample_id!r}')
                rows.append(self._coerce_row(scores[sample_id], expected_width, worker_id, sample_id))
        else:
            rows_sequence = tuple(scores)
            if len(rows_sequence) != len(self._sample_ids):
                raise SparsemaxRoundError(
                    f'worker {worker_id} must submit one row per valid sample')
            rows = [self._coerce_row(row, expected_width, worker_id, sample_id)
                    for row, sample_id in zip(rows_sequence, self._sample_ids, strict=True)]
        normalized = tuple(rows)
        previous = self._submissions.get(worker_id)
        if previous is not None and previous != normalized:
            raise SparsemaxRoundError(f'conflicting score shard from worker {worker_id}')
        self._submissions[worker_id] = normalized

    def submit_shard(self, shard):
        self.submit(shard)

    @staticmethod
    def _coerce_row(row, expected_width, worker, sample_id):
        return _coerce_row_values(
            row, expected_width, f'worker {worker} sample {sample_id!r} score')

    def publish(self):
        """Run the protocol and publish the loss and routed gradients.

        Raises :class:`SparsemaxRoundError` when a worker has not submitted
        or the batch is otherwise incomplete.  On success the result is stored
        as :attr:`latest`, the revision advances and submissions are cleared,
        mirroring :class:`reducecompass.Rounds`.
        """
        if self.missing:
            raise SparsemaxRoundError(f'Sparsemax round is incomplete; missing workers {self.missing}')
        result = _run_protocol(self)
        self._latest = result
        self._revision += 1
        self._submissions = {}
        return result


def _run_protocol(round_obj):
    sample_ids = round_obj.sample_ids
    labels = round_obj.labels
    shards = round_obj.class_shards
    submissions = round_obj._submissions
    n_samples = len(sample_ids)
    n_workers = len(shards)
    bisect_iterations = round_obj._bisect_iterations
    refine_iterations = round_obj._refine_iterations
    wire = round_obj._wire

    messages = []

    def log(phase, sender, receiver, payload):
        messages.append(SparsemaxMessage(phase, sender, receiver, tuple(payload)))

    # Phase 1: per-sample global score bounds from local worker summaries.
    global_min = [float('inf')] * n_samples
    global_max = [float('-inf')] * n_samples
    for worker in range(n_workers):
        payload = []
        for i in range(n_samples):
            row = submissions[worker][i]
            if row:
                local_min = min(row)
                local_max = max(row)
                global_min[i] = min(global_min[i], local_min)
                global_max[i] = max(global_max[i], local_max)
            else:
                # Empty shard: keep payload alignment with a zero placeholder;
                # it contributes no score-derived bound.
                local_min = local_max = 0.0
            payload.extend((local_min, local_max))
        log('bounds-reply', worker, COORDINATOR, payload)
    if any(not isfinite(value) for value in global_min + global_max):
        raise ArithmeticError('failed to establish score bounds')
    low = [global_min[i] - 1.0 for i in range(n_samples)]
    high = list(global_max)
    threshold = [_midpoint(low[i], high[i]) for i in range(n_samples)]

    # Phase 2: distributed bisection on sum_c max(z_c - tau, 0) = 1.
    for _ in range(bisect_iterations):
        for worker in range(n_workers):
            log('probe', COORDINATOR, worker, threshold)
        replies = {}
        for worker in range(n_workers):
            payload = []
            for i in range(n_samples):
                active_sum = fsum(value for value in submissions[worker][i] if value > threshold[i])
                active_count = sum(1 for value in submissions[worker][i] if value > threshold[i])
                payload.append(float(active_count))
                payload.append(active_sum)
            log('probe-reply', worker, COORDINATOR, payload)
            replies[worker] = payload
        for i in range(n_samples):
            count = sum(int(replies[worker][2 * i]) for worker in range(n_workers))
            active_sum = fsum(replies[worker][2 * i + 1] for worker in range(n_workers))
            residual = active_sum - threshold[i] * count - 1.0
            if not isfinite(residual):
                raise ArithmeticError('Sparsemax threshold aggregate overflowed')
            if residual > 0.0:
                low[i] = threshold[i]
            else:
                high[i] = threshold[i]
            threshold[i] = _midpoint(low[i], high[i])

    # Phase 3: exact-support fixed-point polish toward the top-k threshold.
    for _ in range(refine_iterations):
        for worker in range(n_workers):
            log('threshold-polish', COORDINATOR, worker, threshold)
        replies = {}
        for worker in range(n_workers):
            payload = []
            for i in range(n_samples):
                active_sum = fsum(value for value in submissions[worker][i] if value > threshold[i])
                active_count = sum(1 for value in submissions[worker][i] if value > threshold[i])
                payload.append(float(active_count))
                payload.append(active_sum)
            log('support-reply', worker, COORDINATOR, payload)
            replies[worker] = payload
        for i in range(n_samples):
            count = sum(int(replies[worker][2 * i]) for worker in range(n_workers))
            active_sum = fsum(replies[worker][2 * i + 1] for worker in range(n_workers))
            if count == 0:
                continue
            polished = (active_sum - 1.0) / count
            if not isfinite(polished):
                raise ArithmeticError('Sparsemax threshold refinement overflowed')
            threshold[i] = polished

    # Phase 4: publish final thresholds; workers materialize probabilities and
    # gradients locally and return only fixed-width per-sample statistics.
    probabilities = [[None] * n_samples for _ in range(n_workers)]
    gradients = [[None] * n_samples for _ in range(n_workers)]
    p_square_mass = [0.0] * n_samples
    z_square_mass = [0.0] * n_samples
    label_probability = [0.0] * n_samples
    label_score = [0.0] * n_samples
    support_sizes = [0] * n_samples
    for worker in range(n_workers):
        log('final-threshold', COORDINATOR, worker, threshold)
        payload = []
        classes = shards[worker]
        for i in range(n_samples):
            row = submissions[worker][i]
            tau = threshold[i]
            probs = tuple(max(value - tau, 0.0) for value in row)
            label = labels[i]
            grad = tuple(probs[j] - (1.0 if classes[j] == label else 0.0)
                         for j in range(len(classes)))
            probabilities[worker][i] = probs
            gradients[worker][i] = grad
            p_mass = fsum(value * value for value in probs)
            z_mass = fsum(value * value for value in row)
            p_square_mass[i] += p_mass
            z_square_mass[i] += z_mass
            support_sizes[i] += sum(1 for value in row if value > tau)
            if label in classes:
                j = classes.index(label)
                label_probability[i] += probs[j]
                label_score[i] += row[j]
                label_p = probs[j]
                label_z = row[j]
            else:
                label_p = 0.0
                label_z = 0.0
            payload.extend((p_mass, z_mass, label_p, label_z, float(sum(
                1 for value in row if value > tau))))
        log('stats-reply', worker, COORDINATOR, payload)

    per_squared = [0.5 * (p_square_mass[i] + 1.0 - 2.0 * label_probability[i])
                    for i in range(n_samples)]
    per_fy = [0.5 + 0.5 * p_square_mass[i] + threshold[i] - label_score[i]
              for i in range(n_samples)]
    per_paper = [-label_score[i] + 0.5 * z_square_mass[i] - 0.5 * p_square_mass[i]
                 for i in range(n_samples)]
    squared_loss = fsum(per_squared) / n_samples
    fy_loss = fsum(per_fy) / n_samples
    paper_loss = fsum(per_paper) / n_samples
    selected_terms = {'squared': per_squared, 'fy': per_fy, 'paper': per_paper}[round_obj.kind]
    loss = fsum(selected_terms) / n_samples

    trace = SparsemaxTrace(tuple(messages), wire=wire)
    shards_result = SparsemaxGradientShards(
        sample_ids=sample_ids,
        class_shards=shards,
        probabilities=tuple(tuple(row) for row in probabilities),
        gradients=tuple(tuple(row) for row in gradients),
    )
    return SparsemaxResult(
        revision=round_obj.revision,
        sample_ids=sample_ids,
        labels=labels,
        class_count=round_obj._class_count,
        worker_count=n_workers,
        kind=round_obj.kind,
        loss=loss,
        per_sample_loss=tuple(selected_terms),
        squared_loss=squared_loss,
        fy_loss=fy_loss,
        paper_loss=paper_loss,
        thresholds=tuple(threshold),
        support_sizes=tuple(support_sizes),
        trace=trace,
        shards=shards_result,
    )


def run_sparsemax_round(samples, labels, class_shards, score_shards, *, kind='squared',
                        workers=None, bisect_iterations=DEFAULT_BISECT_ITERATIONS,
                        refine_iterations=DEFAULT_REFINE_ITERATIONS, wire=Wire(), revision=0,
                        **round_options):
    """One-shot convenience entry: build, submit all shards and publish.

    ``score_shards`` is either a mapping ``{worker: rows}`` where ``rows`` are
    aligned with ``samples`` (each row aligned with that worker's class ids),
    or an iterable of :class:`ScoreShard` / ``(worker, rows)`` pairs.  Extra
    keyword arguments (for example ``classes=`` or ``valid_samples=``) are
    forwarded to :class:`SparsemaxRound`.
    """
    round_obj = SparsemaxRound(samples, labels, class_shards, workers=workers, kind=kind,
                               bisect_iterations=bisect_iterations,
                               refine_iterations=refine_iterations, wire=wire, revision=revision,
                               **round_options)
    if isinstance(score_shards, Mapping):
        for worker, rows in score_shards.items():
            round_obj.submit(worker, rows)
    else:
        for shard in score_shards:
            if isinstance(shard, ScoreShard):
                round_obj.submit(shard)
            else:
                worker, rows = shard
                round_obj.submit(worker, rows)
    return round_obj.publish()


# Intentional API aliases for callers that name the scenario differently.
sparsemax_round = run_sparsemax_round
sharded_sparsemax = run_sparsemax_round
distributed_sparsemax = run_sparsemax_round
publish_sparsemax = run_sparsemax_round
sparsemax_loss_and_grad = sparsemax_loss_and_gradient

# Class-name aliases mirroring the "round / session / coordinator" vocabulary.
ShardedSparsemax = SparsemaxRound
SparsemaxSession = SparsemaxRound
SparsemaxCoordinator = SparsemaxRound
DistributedSparsemax = SparsemaxRound


def shard_scores(rows, class_shards):
    """Split a centralized ``N x K`` matrix into ``{worker: rows}`` shards."""
    matrix = tuple(rows)
    shards = tuple(class_shards)
    return {
        worker: tuple(tuple(row[class_id] for class_id in classes) for row in matrix)
        for worker, classes in enumerate(shards)
    }
