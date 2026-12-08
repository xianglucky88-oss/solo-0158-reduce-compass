from dataclasses import dataclass, field
from types import MappingProxyType

from .link import Link


@dataclass(frozen=True, slots=True)
class Topology:
    ranks: int
    links: tuple[Link, ...]
    outgoing: object = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        links = tuple(self.links)
        if type(self.ranks) is not int or self.ranks < 1:
            raise ValueError('topology needs positive rank count')
        if any(not isinstance(link, Link) or max(link.sender, link.receiver) >= self.ranks for link in links):
            raise ValueError('link references a missing rank')
        if len({(link.sender, link.receiver) for link in links}) != len(links):
            raise ValueError('duplicate directed link')
        edges = {rank: [] for rank in range(self.ranks)}
        for link in sorted(links, key=lambda link: (link.sender, link.receiver)):
            edges[link.sender].append(link)
        object.__setattr__(self, 'links', links)
        object.__setattr__(self, 'outgoing', MappingProxyType({r: tuple(v) for r, v in edges.items()}))

    @classmethod
    def mesh(cls, ranks, *, latency=3, bytes_per_tick=16):
        return cls(ranks, tuple(Link(a, b, bytes_per_tick, latency)
                                for a in range(ranks) for b in range(ranks) if a != b))
