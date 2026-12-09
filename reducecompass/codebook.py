"""Distributed weighted codebook fitting with same-round quantization.

Embeddings are spread over several endpoints and must be quantized with one
identical new codebook.  The ordinary gradient reduction only merges one flat
tensor per rank with example-count scaling; fitting a codebook additionally
needs nearest-word assignment and per-word weighted sufficient statistics.
This module keeps embeddings and per-row codes on their owning endpoints and
moves only fixed-size aggregates.

One round performs the following deterministic steps:

1. Each endpoint encodes its rows against the *initial* codebook.  Squared
   Euclidean distance is used and an exact tie keeps the smaller word index
   (ascending scan with a strict improvement test).
2. For every word index the endpoints accumulate the weighted mass
   ``W_k = sum(w_i)`` and the weighted embedding sum ``S_k = sum(w_i * x_i)``
   of the rows assigned to that index under the initial codebook.  The flat
   statistic vector has width ``K * (D + 1)``.  The ordered endpoint/row
   accumulation is the deterministic reference result; the same fixed-size
   exchange is also run through the project's ring/doubling/tree collective
   stack (``plan_for`` / ``simulate`` / ``transfer_phase`` / ``Wire``) for
   routing, byte and timing accounting, with an agreement check against the
   ordered reference.
3. The new word is the weighted centroid ``S_k / W_k`` when the reduced mass
   is positive.  A word without any valid sample weight keeps its initial
   value.  Every endpoint derives the same new codebook from the same global
   statistics, so publication is atomic within the round.
4. Every endpoint re-encodes its own rows against the *new* codebook with the
   same tie rule.  The local weighted squared errors are reduced as a single
   scalar and the full-batch weighted mean squared reconstruction error is
   reported together with the new codes and codebook.

With codebook size ``K``, embedding width ``D`` and endpoint count ``P`` fixed,
the communicated payload is ``O(K * D + P)`` scalars (plus link accounting
headers); it never grows with the number of rows ``N``.
"""

from dataclasses import dataclass
from math import isfinite

from .comparison import Agreement, compare
from .packet import Packet
from .plan import plan_for
from .simulation import simulate
from .topology import Topology
from .trace import Trace
from .transfer import transfer_phase
from .wire import Wire

__all__ = (
    'Codebook',
    'CodebookEndpoint',
    'Endpoint',
    'CodebookShard',
    'CodebookTraffic',
    'CodebookRoundResult',
    'CodebookResult',
    'CodebookFit',
    'CodebookRound',
    'CodebookFitter',
    'DistributedCodebook',
    'coerce_codebook',
    'squared_distance',
    'distance_squared',
    'nearest_code',
    'nearest_codeword',
    'encode_rows',
    'encode',
    'quantize',
    'quantize_rows',
    'quantize_embeddings',
    'codebook_encode',
    'nearest_codes',
    'assign_codes',
    'accumulate_group_stats',
    'weighted_reconstruction_sse',
    'weighted_mean_squared_error',
    'build_updated_codebook',
    'update_codebook',
    'codebook_round',
    'fit_codebook',
    'distributed_codebook',
    'distributed_quantization',
    'fit_distributed_codebook',
    'distributed_codebook_fit',
    'run_codebook_round',
    'run_codebook',
    'codebook_update',
    'codebook_fit',
)


def _finite_matrix(rows, width=None, *, name='embeddings'):
    """Coerce a row-major numeric matrix to finite float tuples."""
    try:
        matrix = tuple(tuple(map(float, row)) for row in rows)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{name} must be a matrix of finite numbers') from exc
    if not matrix:
        return ()
    row_width = len(matrix[0])
    if row_width < 1 or any(len(row) != row_width for row in matrix):
        raise ValueError(f'{name} must contain non-empty rectangular rows')
    if width is not None and row_width != width:
        raise ValueError(f'{name} width {row_width} does not match codebook width {width}')
    if not all(all(map(isfinite, row)) for row in matrix):
        raise ValueError(f'{name} must contain only finite values')
    return matrix


def _finite_vector(vector, width=None, *, name='vector'):
    try:
        row = tuple(map(float, vector))
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{name} must be a finite numeric vector') from exc
    if not row or (width is not None and len(row) != width):
        raise ValueError(f'{name} must have width {width}')
    if not all(map(isfinite, row)):
        raise ValueError(f'{name} must contain only finite values')
    return row


def _finite_weights(weights, count):
    try:
        values = tuple(map(float, weights))
    except (TypeError, ValueError) as exc:
        raise ValueError('sample weights must be finite nonnegative numbers') from exc
    if len(values) != count:
        raise ValueError('sample weights must align one-to-one with embeddings')
    if any(not isfinite(weight) or weight < 0.0 for weight in values):
        raise ValueError('sample weights must be finite and nonnegative')
    return values


@dataclass(frozen=True, slots=True)
class Codebook:
    """A fixed-size collection of codeword vectors."""

    vectors: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        vectors = _finite_matrix(self.vectors, name='codebook')
        if not vectors:
            raise ValueError('codebook needs at least one codeword')
        object.__setattr__(self, 'vectors', vectors)

    @property
    def size(self):
        """Number of codewords ``K``."""
        return len(self.vectors)

    @property
    def width(self):
        """Embedding dimension ``D``."""
        return len(self.vectors[0])

    @property
    def codewords(self):
        """The codeword rows (alias for :attr:`vectors`)."""
        return self.vectors

    def __len__(self):
        return len(self.vectors)

    def __getitem__(self, index):
        return self.vectors[index]

    def __iter__(self):
        return iter(self.vectors)


def coerce_codebook(codebook):
    """Return a :class:`Codebook`, accepting a raw row sequence as well."""
    if isinstance(codebook, Codebook):
        return codebook
    return Codebook(codebook)


@dataclass(frozen=True, slots=True)
class CodebookEndpoint:
    """Embeddings and per-row weights owned by one endpoint/rank."""

    rank: int
    embeddings: tuple[tuple[float, ...], ...]
    weights: tuple[float, ...]

    def __post_init__(self):
        if type(self.rank) is not int or self.rank < 0:
            raise ValueError('endpoint rank must be a nonnegative integer')
        rows = _finite_matrix(self.embeddings, name=f'endpoint {self.rank} embeddings')
        weights = _finite_weights(self.weights, len(rows))
        object.__setattr__(self, 'embeddings', rows)
        object.__setattr__(self, 'weights', weights)

    @property
    def samples(self):
        return len(self.embeddings)

    @property
    def width(self):
        return len(self.embeddings[0]) if self.embeddings else 0


# Convenience aliases for the endpoint shard.
Endpoint = CodebookEndpoint
CodebookShard = CodebookEndpoint
EndpointShard = CodebookEndpoint


def squared_distance(left, right):
    """Squared Euclidean distance between two equal-width vectors."""
    if len(left) != len(right):
        raise ValueError('vectors must have the same width')
    return sum((a - b) * (a - b) for a, b in zip(left, right, strict=True))


distance_squared = squared_distance


def nearest_code(vector, codebook):
    """Index of the nearest codeword.

    Indices are scanned in ascending order and the winner is replaced only on a
    strictly smaller distance, so an exact tie resolves to the smaller index.
    """
    book = coerce_codebook(codebook)
    row = _finite_vector(vector, width=book.width)
    best_index = 0
    best_distance = squared_distance(row, book.vectors[0])
    for index in range(1, book.size):
        distance = squared_distance(row, book.vectors[index])
        if distance < best_distance:
            best_distance = distance
            best_index = index
    return best_index


nearest_codeword = nearest_code


def encode_rows(embeddings, codebook):
    """Encode every row with its nearest codeword (ties -> smaller index)."""
    book = coerce_codebook(codebook)
    matrix = _finite_matrix(embeddings, width=book.width)
    return tuple(nearest_code(row, book) for row in matrix)


encode = encode_rows
quantize = encode_rows
quantize_rows = encode_rows
quantize_embeddings = encode_rows
codebook_encode = encode_rows
nearest_codes = encode_rows
assign_codes = encode_rows


def accumulate_group_stats(matrix, weights, codes, size, width):
    """Accumulate ``W_k`` and ``S_k`` for the given per-row assignments."""
    weight_totals = [0.0] * size
    weighted_sums = [[0.0] * width for _ in range(size)]
    for row, weight, code in zip(matrix, weights, codes, strict=True):
        if type(code) is not int or not 0 <= code < size:
            raise ValueError('code indices must be integers inside the codebook')
        weight_totals[code] += weight
        sums = weighted_sums[code]
        for dimension, value in enumerate(row):
            sums[dimension] += weight * value
    return tuple(weight_totals), tuple(tuple(sums_row) for sums_row in weighted_sums)


def weighted_reconstruction_sse(embeddings, weights, codebook, codes):
    """Total weighted squared reconstruction error for explicit row codes."""
    book = coerce_codebook(codebook)
    matrix = _finite_matrix(embeddings, width=book.width, name='embeddings')
    weight_values = _finite_weights(weights, len(matrix))
    codes = tuple(codes)
    if len(codes) != len(matrix) or any(
            type(code) is not int or not 0 <= code < book.size for code in codes):
        raise ValueError('codes must be integers inside the codebook aligned with rows')
    total = 0.0
    for row, weight, code in zip(matrix, weight_values, codes, strict=True):
        total += weight * squared_distance(row, book.vectors[code])
    return total


def weighted_mean_squared_error(embeddings, weights, codebook, codes=None):
    """Full-batch weighted mean squared reconstruction error.

    When ``codes`` is omitted every row is encoded with the nearest word of
    ``codebook`` (ties -> smaller index).  A zero total valid weight yields
    the conventional zero mean.
    """
    book = coerce_codebook(codebook)
    matrix = _finite_matrix(embeddings, width=book.width, name='embeddings')
    weight_values = _finite_weights(weights, len(matrix))
    if codes is None:
        codes = encode_rows(matrix, book)
    total_error = weighted_reconstruction_sse(matrix, weight_values, book, codes)
    total_weight = sum(weight_values)
    return total_error / total_weight if total_weight > 0.0 else 0.0


def build_updated_codebook(initial_codebook, weight_totals, weighted_sums):
    """Build the next codebook from reduced per-word sufficient statistics.

    Words with non-positive reduced weight keep the initial codeword; every
    other word becomes the weighted centroid ``S_k / W_k``, the minimizer of
    the group's weighted squared reconstruction error.
    """
    old = coerce_codebook(initial_codebook)
    weight_totals = tuple(weight_totals)
    weighted_sums = tuple(tuple(row) for row in weighted_sums)
    if len(weight_totals) != old.size or len(weighted_sums) != old.size:
        raise ValueError('group statistics must cover every codeword exactly once')
    if any(len(row) != old.width for row in weighted_sums):
        raise ValueError('group sum width does not match the codebook width')
    updated = []
    for index in range(old.size):
        total_weight = weight_totals[index]
        if total_weight > 0.0:
            updated.append(tuple(value / total_weight for value in weighted_sums[index]))
        else:
            updated.append(old.vectors[index])
    return Codebook(tuple(updated))


def update_codebook(codebook, embeddings, weights=None, *, codes=None):
    """Centralized one-step weighted codebook update on a single batch.

    Assignments default to nearest encoding against ``codebook`` (the initial
    book).  This is the reference math for one codebook round's M-step; the
    distributed :func:`codebook_round` produces the same update from
    per-endpoint sufficient statistics.
    """
    book = coerce_codebook(codebook)
    matrix = _finite_matrix(embeddings, width=book.width, name='embeddings')
    if weights is None:
        weights = (1.0,) * len(matrix)
    weight_values = _finite_weights(weights, len(matrix))
    if codes is None:
        codes = encode_rows(matrix, book)
    else:
        codes = tuple(codes)
        if len(codes) != len(matrix):
            raise ValueError('codes must align one-to-one with embeddings')
        if any(type(code) is not int or not 0 <= code < book.size for code in codes):
            raise ValueError('code indices must be integers inside the codebook')
    totals, sums = accumulate_group_stats(matrix, weight_values, codes, book.size, book.width)
    return build_updated_codebook(book, totals, sums)


@dataclass(frozen=True, slots=True)
class CodebookTraffic:
    """Communication accounting for one codebook round.

    The two collective stages carry a fixed-width statistic vector
    (``K * (D + 1)`` scalars) and one error scalar; none of the sizes depend
    on the row count ``N``.
    """

    algorithm: str
    ranks: int
    size: int
    width: int
    stats_trace: Trace
    error_trace: Trace
    wire: Wire

    @property
    def stat_width(self):
        """Flat sufficient-statistic width ``K * (D + 1)``."""
        return self.size * (self.width + 1)

    @property
    def error_width(self):
        return 1

    @property
    def codebook_entries(self):
        """Logical size of the published codebook ``K * D``."""
        return self.size * self.width

    @property
    def trace(self):
        """Combined trace of the statistics and error reductions."""
        return Trace(self.stats_trace.phases + self.error_trace.phases)

    @property
    def bytes_on_links(self):
        return self.stats_trace.bytes_on_links + self.error_trace.bytes_on_links

    @property
    def ticks(self):
        return self.stats_trace.ticks + self.error_trace.ticks

    @property
    def message_count(self):
        return sum(len(phase.transits) for phase in self.trace.phases)


@dataclass(frozen=True, slots=True)
class CodebookRoundResult:
    """The published state of one codebook round.

    The new :attr:`codebook` is identical at every endpoint; :attr:`codes`
    holds each endpoint's rows encoded against that new codebook and stays on
    that endpoint in the real deployment.
    """

    revision: int
    algorithm: str
    initial_codebook: Codebook
    codebook: Codebook
    endpoints: tuple[CodebookEndpoint, ...]
    initial_codes: tuple[tuple[int, ...], ...]
    codes: tuple[tuple[int, ...], ...]
    group_weights: tuple[float, ...]
    group_sums: tuple[tuple[float, ...], ...]
    endpoint_weights: tuple[float, ...]
    endpoint_squared_errors: tuple[float, ...]
    total_weight: float
    mean_squared_error: float
    fit_mean_squared_error: float
    sample_count: int
    traffic: CodebookTraffic
    agreement: Agreement

    @property
    def mse(self):
        return self.mean_squared_error

    @property
    def reconstruction_error(self):
        return self.mean_squared_error

    @property
    def new_codebook(self):
        return self.codebook

    @property
    def old_codebook(self):
        return self.initial_codebook

    @property
    def encodings(self):
        return self.codes

    @property
    def endpoint_codes(self):
        return self.codes

    @property
    def ranks(self):
        return len(self.endpoints)

    @property
    def bytes_on_links(self):
        return self.traffic.bytes_on_links

    @property
    def ticks(self):
        return self.traffic.ticks

    @property
    def trace(self):
        return self.traffic.trace

    def codes_at(self, rank):
        """Return the new-codebook codes stored on the given endpoint."""
        if type(rank) is not int or not 0 <= rank < len(self.endpoints):
            raise IndexError('endpoint rank outside codebook round')
        return self.codes[rank]

    def __len__(self):
        return self.codebook.size

    def __getitem__(self, index):
        return self.codebook[index]


# Short alias used by callers that think of the result as the fitted book.
CodebookResult = CodebookRoundResult
CodebookFit = CodebookRoundResult


def _endpoint_from_item(position, item):
    if isinstance(item, CodebookEndpoint):
        return item
    if isinstance(item, (tuple, list)):
        if len(item) == 2:
            embeddings, weights = item
            return CodebookEndpoint(position, embeddings, weights)
        if len(item) == 3 and type(item[0]) is int:
            rank, embeddings, weights = item
            return CodebookEndpoint(rank, embeddings, weights)
    raise ValueError('each endpoint must be a CodebookEndpoint or (embeddings, weights) pair')


def _normalize_endpoints(endpoints):
    """Normalize endpoint inputs to rank-ordered :class:`CodebookEndpoint`."""
    if isinstance(endpoints, CodebookEndpoint):
        ranked = ((endpoints.rank, endpoints),)
    elif isinstance(endpoints, dict):
        ranked = tuple(sorted(endpoints.items(), key=lambda entry: entry[0]))
    else:
        try:
            raw_items = tuple(endpoints)
        except TypeError as exc:
            raise ValueError('endpoints must be a sequence of endpoint shards') from exc
        ranked = tuple(enumerate(raw_items))

    mapping_form = isinstance(endpoints, dict)
    normalized = []
    for rank_hint, item in ranked:
        shard = _endpoint_from_item(rank_hint, item)
        if mapping_form and (type(rank_hint) is not int or rank_hint < 0 or shard.rank != rank_hint):
            raise ValueError('endpoint mapping keys must be nonnegative ranks matching the shard')
        normalized.append(shard)
    if not normalized:
        raise ValueError('codebook round needs at least one endpoint')
    if len({shard.rank for shard in normalized}) != len(normalized):
        raise ValueError('duplicate endpoint rank')
    ordered = tuple(sorted(normalized, key=lambda shard: shard.rank))
    if tuple(shard.rank for shard in ordered) != tuple(range(len(ordered))):
        raise ValueError('endpoint ranks must cover 0..P-1 exactly once')
    return ordered


def _all_reduce_flat(vectors, topology, algorithm, wire):
    """Run a flat vector all-reduce through the simulated collective stack.

    Returns the per-rank output tuples and the link trace.  Every rank ends
    with the identical reduced vector and full rank provenance.
    """
    vectors = tuple(tuple(float(value) for value in vector) for vector in vectors)
    ranks = topology.ranks
    if len(vectors) != ranks:
        raise ValueError('one statistic vector is required per endpoint')
    width = len(vectors[0])
    if width < 1 or any(len(vector) != width for vector in vectors):
        raise ValueError('statistic vectors must be non-empty and rectangular')
    plan = plan_for(algorithm, ranks, width)
    trace = simulate(plan, topology, wire=wire)
    state = [
        [Packet(vector[chunk.start:chunk.stop], frozenset((rank,))) for chunk in plan.chunks]
        for rank, vector in enumerate(vectors)
    ]
    for phase in plan.phases:
        transfer_phase(state, phase)
    required = frozenset(range(ranks))
    if any(packet.sources != required for chunks in state for packet in chunks):
        raise RuntimeError('collective ended with incomplete rank provenance')
    outputs = tuple(
        tuple(value for packet in chunks for value in packet.values)
        for chunks in state
    )
    return outputs, trace


def codebook_round(codebook, endpoints, *, revision=0, topology=None, algorithm='ring',
                  wire=Wire(), atol=1e-12, rtol=1e-10):
    """Fit one new codebook from distributed endpoints and publish same-round codes.

    Parameters
    ----------
    codebook:
        Initial codebook (a :class:`Codebook` or raw ``K x D`` rows).
    endpoints:
        Rank-ordered sequence of :class:`CodebookEndpoint` shards or
        ``(embeddings, weights)`` pairs.  Embeddings and codes stay local.
    revision:
        Non-negative round revision carried on the result.
    topology:
        Simulation topology; defaults to a fully connected mesh with ``P``
        ranks.  Its rank count must match the endpoint count.
    algorithm:
        Collective used for the fixed-size statistic and error reductions:
        ``'ring'`` (default, any ``P``), ``'doubling'`` (power-of-two ``P``)
        or ``'tree'``.
    wire:
        Wire accounting used for the communication trace.
    atol, rtol:
        Tolerances for the agreement between the simulated collective result
        and the deterministic ordered reference accumulation.

    Returns
    -------
    CodebookRoundResult
        The new codebook, per-endpoint codes under it, the batch weighted MSE
        and the fixed-size communication accounting.
    """
    if type(revision) is not int or revision < 0:
        raise ValueError('revision must be a nonnegative integer')
    if min(atol, rtol) < 0 or not isfinite(atol) or not isfinite(rtol):
        raise ValueError('tolerances must be finite and nonnegative')
    book0 = coerce_codebook(codebook)
    shards = _normalize_endpoints(endpoints)
    endpoint_count = len(shards)
    size, width = book0.size, book0.width
    for shard in shards:
        _finite_matrix(shard.embeddings, width=width,
                       name=f'endpoint {shard.rank} embeddings')
    if topology is None:
        topology = Topology.mesh(endpoint_count)
    if topology.ranks != endpoint_count:
        raise ValueError('topology rank count does not match the endpoint count')

    sample_count = sum(shard.samples for shard in shards)

    # Stage 1: assign against the initial codebook and accumulate the fixed
    # per-word sufficient statistics on every endpoint.
    initial_codes = []
    local_statistics = []
    canonical_weights = [0.0] * size
    canonical_sums = [[0.0] * width for _ in range(size)]
    endpoint_weights = []
    for shard in shards:
        codes = encode_rows(shard.embeddings, book0)
        initial_codes.append(codes)
        totals, sums = accumulate_group_stats(
            shard.embeddings, shard.weights, codes, size, width)
        local_statistics.append(
            tuple(totals) + tuple(value for sums_row in sums for value in sums_row))
        endpoint_weights.append(sum(shard.weights))
        for index in range(size):
            canonical_weights[index] += totals[index]
            for dimension in range(width):
                canonical_sums[index][dimension] += sums[index][dimension]

    canonical_statistics = (
        tuple(canonical_weights)
        + tuple(value for sums_row in canonical_sums for value in sums_row)
    )
    group_weights = tuple(canonical_weights)
    group_sums = tuple(tuple(sums_row) for sums_row in canonical_sums)
    total_weight = sum(endpoint_weights)

    # The fixed-size statistic exchange is modeled through the same collective
    # stack as gradient reduction; its trace accounts for traffic and its
    # output is checked against the deterministic ordered reference above.
    stat_outputs, stats_trace = _all_reduce_flat(
        local_statistics, topology, algorithm, wire)
    agreement = compare(
        stat_outputs, canonical_statistics, atol=atol, rtol=rtol)

    book1 = build_updated_codebook(book0, group_weights, group_sums)

    # Stage 2: same-round quantization against the NEW codebook plus the
    # full-batch weighted squared reconstruction error.
    new_codes = []
    endpoint_errors = []
    endpoint_fit_errors = []
    local_errors = []
    for shard, init_codes in zip(shards, initial_codes, strict=True):
        codes = encode_rows(shard.embeddings, book1)
        new_codes.append(codes)
        weighted_error = 0.0
        fit_error = 0.0
        for row, weight, code, initial_code in zip(
                shard.embeddings, shard.weights, codes, init_codes, strict=True):
            weighted_error += weight * squared_distance(row, book1.vectors[code])
            fit_error += weight * squared_distance(row, book1.vectors[initial_code])
        endpoint_errors.append(weighted_error)
        endpoint_fit_errors.append(fit_error)
        local_errors.append((weighted_error,))

    # The error scalar is itself a fixed-width collective; its trace joins the
    # traffic accounting.  The published mean uses the ordered batch sum.
    _, error_trace = _all_reduce_flat(local_errors, topology, algorithm, wire)
    total_error = sum(endpoint_errors)
    total_fit_error = sum(endpoint_fit_errors)

    if total_weight > 0.0:
        mean_squared_error = total_error / total_weight
        fit_mean_squared_error = total_fit_error / total_weight
    else:
        # Every row lacks valid weight mass: every word keeps its old value
        # and the weighted error has zero mass; report the conventional zero.
        mean_squared_error = 0.0
        fit_mean_squared_error = 0.0

    traffic = CodebookTraffic(
        algorithm=algorithm,
        ranks=endpoint_count,
        size=size,
        width=width,
        stats_trace=stats_trace,
        error_trace=error_trace,
        wire=wire,
    )
    return CodebookRoundResult(
        revision=revision,
        algorithm=algorithm,
        initial_codebook=book0,
        codebook=book1,
        endpoints=shards,
        initial_codes=tuple(initial_codes),
        codes=tuple(new_codes),
        group_weights=group_weights,
        group_sums=group_sums,
        endpoint_weights=tuple(endpoint_weights),
        endpoint_squared_errors=tuple(endpoint_errors),
        total_weight=total_weight,
        mean_squared_error=mean_squared_error,
        fit_mean_squared_error=fit_mean_squared_error,
        sample_count=sample_count,
        traffic=traffic,
        agreement=agreement,
    )


fit_codebook = codebook_round
distributed_codebook = codebook_round
distributed_quantization = codebook_round
fit_distributed_codebook = codebook_round
distributed_codebook_fit = codebook_round
run_codebook_round = codebook_round
run_codebook = codebook_round
codebook_update = codebook_round
codebook_fit = codebook_round


class CodebookRound:
    """Configurable runner for repeated :func:`codebook_round` invocations."""

    def __init__(self, codebook, *, revision=0, topology=None, algorithm='ring',
                 wire=Wire(), atol=1e-12, rtol=1e-10):
        self.codebook = coerce_codebook(codebook)
        self.revision = revision
        self.topology = topology
        self.algorithm = algorithm
        self.wire = wire
        self.atol = atol
        self.rtol = rtol

    def run(self, endpoints):
        return codebook_round(
            self.codebook, endpoints,
            revision=self.revision, topology=self.topology, algorithm=self.algorithm,
            wire=self.wire, atol=self.atol, rtol=self.rtol)

    def fit(self, endpoints):
        return self.run(endpoints)

    def __call__(self, endpoints):
        return self.run(endpoints)


CodebookFitter = CodebookRound
DistributedCodebook = CodebookRound
