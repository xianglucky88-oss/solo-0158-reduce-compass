from dataclasses import dataclass
from math import isfinite
from .weights import merge_values


@dataclass(frozen=True, slots=True)
class Packet:
    values: tuple[float, ...]
    sources: frozenset[int]

    def merge(self, other):
        if not self.sources.isdisjoint(other.sources):
            raise RuntimeError('duplicate partial contribution in reduction')
        return Packet(merge_values(self.values, other.values), self.sources | other.sources)


def merge_sparse_slots(left, right):
    """Merge two chunk slots where ``None`` marks a field entry never supplied."""
    if left is None:
        return right
    if right is None:
        return left
    total = left + right
    if not isfinite(total):
        raise ArithmeticError('weighted reduction overflowed')
    return total


@dataclass(frozen=True, slots=True)
class SparsePacket:
    """A chunk payload with per-entry presence.

    ``values`` mirrors the chunk's flat positions; ``None`` entries are
    gradient placeholders for fields absent from the accumulated contributions
    and never count as transmitted entries.
    """

    values: tuple
    sources: frozenset[int]

    @property
    def entries(self):
        return sum(value is not None for value in self.values)

    def merge(self, other):
        if not self.sources.isdisjoint(other.sources):
            raise RuntimeError('duplicate partial contribution in reduction')
        merged = tuple(merge_sparse_slots(left, right)
                       for left, right in zip(self.values, other.values, strict=True))
        return SparsePacket(merged, self.sources | other.sources)
