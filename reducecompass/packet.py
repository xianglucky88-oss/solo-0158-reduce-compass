from dataclasses import dataclass
from .weights import merge_values


@dataclass(frozen=True, slots=True)
class Packet:
    values: tuple[float, ...]
    sources: frozenset[int]

    def merge(self, other):
        if not self.sources.isdisjoint(other.sources):
            raise RuntimeError('duplicate partial contribution in reduction')
        return Packet(merge_values(self.values, other.values), self.sources | other.sources)
