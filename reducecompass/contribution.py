from dataclasses import dataclass
from math import isfinite
from .flatten import flatten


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
