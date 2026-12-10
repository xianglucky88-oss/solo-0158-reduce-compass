"""Per-rank signals of a linear layer, paired by effective sample identity.

A rank owns the activation rows and the backward rows for its local samples.
The two streams may be stored or transmitted in different orders; every sample
is identified by its own stable identity, so the activation of a sample is
always paired with that sample's backward signal.  Row data never leaves the
rank.
"""
from dataclasses import dataclass
from math import isfinite


def _plain_number(value, label):
    number = float(value)
    if not isfinite(number):
        raise ValueError(f'{label} must be finite')
    return number


def _identity(identity):
    if (type(identity) is int and identity >= 0) or (isinstance(identity, str) and identity):
        return identity
    raise ValueError('sample identity must be a nonnegative integer or a non-empty string')


@dataclass(frozen=True, slots=True)
class LinearShape:
    """Input and output width of the linear layer's weight matrix ``(out, in)``."""

    inputs: int
    outputs: int

    def __post_init__(self):
        if type(self.inputs) is not int or type(self.outputs) is not int:
            raise ValueError('linear layer widths must be integers')
        if self.inputs < 1 or self.outputs < 1:
            raise ValueError('linear layer widths must be positive')


@dataclass(frozen=True, slots=True)
class Signal:
    """One activation or backward row tagged with the sample it belongs to."""

    identity: object
    values: tuple[float, ...]

    def __post_init__(self):
        _identity(self.identity)
        values = tuple(float(value) for value in self.values)
        if not values or not all(map(isfinite, values)):
            raise ValueError('signal rows need finite values')
        object.__setattr__(self, 'values', values)


def _signals(source, label):
    if source is None:
        return ()
    if hasattr(source, 'items'):
        pairs = source.items()
    else:
        pairs = source
    result = []
    for entry in pairs:
        if isinstance(entry, Signal):
            result.append(entry)
            continue
        try:
            identity, values = entry
        except (TypeError, ValueError):
            raise ValueError(f'{label} entries must be signals or (identity, values) pairs') from None
        result.append(Signal(identity, tuple(values)))
    return tuple(result)


def _weights(weights, identities):
    if weights is None:
        return tuple((identity, 1.0) for identity in identities)
    if hasattr(weights, 'items'):
        pairs = tuple(weights.items())
    else:
        pairs = tuple(weights)
    seen = set()
    result = {}
    for pair in pairs:
        try:
            identity, value = pair
        except (TypeError, ValueError):
            raise ValueError('sample weights must be (identity, weight) pairs') from None
        if identity in seen:
            raise ValueError('duplicate sample weight')
        seen.add(identity)
        result[identity] = _plain_number(value, 'sample weight')
        if result[identity] < 0.0:
            raise ValueError('sample weights must be nonnegative')
    unknown = seen - set(identities)
    if unknown:
        raise ValueError('sample weight references an unknown sample identity')
    return tuple((identity, result.get(identity, 1.0)) for identity in sorted(identities, key=repr))


@dataclass(frozen=True, slots=True)
class LinearContribution:
    """A rank's activation rows and backward rows for the same local samples."""

    shape: LinearShape
    rank: int
    revision: int
    activations: tuple[Signal, ...]
    backwards: tuple[Signal, ...]
    weights: tuple[tuple[object, float], ...] = ()

    def __post_init__(self):
        if not isinstance(self.shape, LinearShape):
            raise ValueError('linear contribution needs a linear shape')
        if type(self.rank) is not int or self.rank < 0:
            raise ValueError('rank must be a nonnegative integer')
        if type(self.revision) is not int or self.revision < 0:
            raise ValueError('revision must be a nonnegative integer')
        activations = _signals(self.activations, 'activations')
        backwards = _signals(self.backwards, 'backwards')
        identities = [signal.identity for signal in activations]
        if len(set(identities)) != len(identities):
            raise ValueError('duplicate activation sample identity')
        identities = [signal.identity for signal in backwards]
        if len(set(identities)) != len(identities):
            raise ValueError('duplicate backward sample identity')
        activation_ids = {signal.identity for signal in activations}
        backward_ids = {signal.identity for signal in backwards}
        if activation_ids != backward_ids:
            raise ValueError('activation and backward signals must describe the same samples')
        if any(len(signal.values) != self.shape.inputs for signal in activations):
            raise ValueError('activation width does not match the linear input width')
        if any(len(signal.values) != self.shape.outputs for signal in backwards):
            raise ValueError('backward width does not match the linear output width')
        weights = _weights(self.weights, activation_ids)
        if not activations or sum(weight for _, weight in weights) <= 0.0:
            raise ValueError('a linear contribution needs at least one effective sample')
        object.__setattr__(self, 'activations', activations)
        object.__setattr__(self, 'backwards', backwards)
        object.__setattr__(self, 'weights', weights)

    @property
    def samples(self):
        return len(self.activations)

    @property
    def weight(self):
        return sum(weight for _, weight in self.weights)


def linear_contribution(shape, rank, revision, activations, backwards, weights=None):
    """Build a validated :class:`LinearContribution` from plain rows.

    ``activations`` and ``backwards`` may be mappings or iterables of
    ``Signal`` / ``(identity, values)`` entries and may be ordered differently.
    ``weights`` is optional and only names samples that need a non-unit weight.
    """
    activations = _signals(activations, 'activations')
    backwards = _signals(backwards, 'backwards')
    identities = {signal.identity for signal in activations}
    if identities != {signal.identity for signal in backwards}:
        raise ValueError('activation and backward signals must describe the same samples')
    return LinearContribution(shape, rank, revision, activations, backwards,
                              _weights(weights, identities) if weights else ())


def ordered_linear_contributions(contributions, ranks, revision):
    """Validate one contribution per rank for a single revision and shape."""
    if type(ranks) is not int or ranks < 1 or type(revision) is not int or revision < 0:
        raise ValueError('rank count and revision must be valid integers')
    contributions = tuple(contributions)
    if len(contributions) != ranks or {item.rank for item in contributions} != set(range(ranks)):
        raise ValueError('collective needs exactly one linear contribution per rank')
    shape = contributions[0].shape
    if any(item.revision != revision or item.shape != shape for item in contributions):
        raise ValueError('mixed revision or linear shape')
    ordered = tuple(sorted(contributions, key=lambda item: item.rank))
    if sum(item.weight for item in ordered) <= 0.0:
        raise ValueError('a collective needs at least one effective sample')
    return ordered
