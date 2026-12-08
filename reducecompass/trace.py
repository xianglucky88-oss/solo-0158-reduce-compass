from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PhaseTrace:
    name: str
    transits: tuple

    @property
    def ticks(self):
        return max((transit.arrival for transit in self.transits), default=0)

    @property
    def bytes_on_links(self):
        return sum(transit.byte_count * len(transit.edges) for transit in self.transits)


@dataclass(frozen=True, slots=True)
class Trace:
    phases: tuple[PhaseTrace, ...]

    @property
    def ticks(self):
        return sum(p.ticks for p in self.phases)

    @property
    def bytes_on_links(self):
        return sum(p.bytes_on_links for p in self.phases)
