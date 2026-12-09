from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType
from collections.abc import Mapping
from .flatten import flatten
from .schema import Schema


@dataclass(frozen=True, slots=True)
class Contribution:
    schema: object
    rank: int
    revision: int
    examples: int
    values: tuple[float, ...]

    def __post_init__(self):
        values = tuple(map(float, self.values))
        if (type(self.rank) is not int or self.rank < 0 or type(self.revision) is not int or self.revision < 0
                or type(self.examples) is not int or not 0 <= self.examples <= 2**53
                or len(values) != self.schema.width or not all(map(isfinite, values))):
            raise ValueError('invalid contribution metadata or flat values')
        object.__setattr__(self, 'values', values)


def contribution(schema, rank, revision, examples, tensors):
    return Contribution(schema, rank, revision, examples, flatten(schema, tensors))


@dataclass(frozen=True, slots=True)
class FieldPart:
    """One rank's gradient for a single field and that field's effective samples.

    Unlike :class:`Contribution`, a part carries its own sample count so that
    different fields on the same rank may be weighted by different denominators.
    """

    values: tuple[float, ...]
    examples: int

    def __post_init__(self):
        values = tuple(map(float, self.values))
        if (type(self.examples) is not int or not 0 <= self.examples <= 2**53
                or not values or not all(map(isfinite, values))):
            raise ValueError('invalid field part values or sample count')
        object.__setattr__(self, 'values', values)


@dataclass(frozen=True, slots=True)
class FieldContribution:
    """A rank's round input covering an arbitrary subset of schema fields.

    An empty ``parts`` mapping denotes a pure forwarding rank: it still joins
    every collective phase and receives the published round result, but it
    supplies no gradient for any field.
    """

    schema: Schema
    rank: int
    revision: int
    parts: Mapping[str, FieldPart]

    def __post_init__(self):
        if (type(self.rank) is not int or self.rank < 0
                or type(self.revision) is not int or self.revision < 0
                or not isinstance(self.schema, Schema)):
            raise ValueError('invalid field contribution metadata')
        if not isinstance(self.parts, Mapping):
            raise ValueError('field parts must be a mapping of field name to FieldPart')
        frozen_parts = {}
        for name, part in self.parts.items():
            if not isinstance(name, str) or not name or not isinstance(part, FieldPart):
                raise ValueError('field parts must map field names to FieldPart')
            field = next((candidate for candidate in self.schema.fields if candidate.name == name), None)
            if field is None:
                raise ValueError(f'unknown tensor field {name!r} in schema')
            if len(part.values) != field.width:
                raise ValueError(f'field {name!r} needs width {field.width}, got {len(part.values)}')
            frozen_parts[name] = part
        object.__setattr__(self, 'parts', MappingProxyType(frozen_parts))


def field_contribution(schema, rank, revision, examples, tensors):
    """Build a :class:`FieldContribution`.

    ``tensors`` maps each supplied field name to either a finite numeric
    sequence (weighted with the rank-level ``examples`` count, mirroring
    :func:`contribution`) or a :class:`FieldPart` carrying the field's own
    effective sample count.  Omitted field names are simply absent.
    """
    if type(examples) is not int or not 0 <= examples <= 2**53:
        raise ValueError('invalid contribution examples')
    if not isinstance(tensors, Mapping):
        raise ValueError('tensors must map field names to gradients or FieldPart')
    parts = {}
    for name, data in tensors.items():
        field = next((candidate for candidate in schema.fields if candidate.name == name), None)
        if field is None:
            raise ValueError(f'unknown tensor field {name!r} in schema')
        if isinstance(data, FieldPart):
            part = data
        else:
            values = tuple(map(float, data))
            if len(values) != field.width or not all(map(isfinite, values)):
                raise ValueError(f'tensor {name} has invalid values or width')
            part = FieldPart(values, examples)
        if len(part.values) != field.width:
            raise ValueError(f'field {name!r} needs width {field.width}, got {len(part.values)}')
        parts[name] = part
    return FieldContribution(schema, rank, revision, parts)


# Descriptive aliases for the partial-field entry point.
sparse_contribution = field_contribution
partial_contribution = field_contribution
SparseContribution = FieldContribution
FieldGradient = FieldPart
FieldSample = FieldPart
