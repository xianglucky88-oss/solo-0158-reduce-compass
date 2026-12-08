from dataclasses import dataclass
from .plan import plan_for
from .routing import Unreachable
from .simulation import simulate
from .wire import Wire


@dataclass(frozen=True, slots=True)
class Estimate:
    algorithm: str
    ticks: int
    bytes_on_links: int


def rank_plans(topology, width, *, candidates=('ring', 'doubling', 'tree'), wire=Wire()):
    estimates = []
    for name in candidates:
        if name == 'doubling' and topology.ranks & (topology.ranks - 1):
            continue
        plan = plan_for(name, topology.ranks, width)
        try:
            trace = simulate(plan, topology, wire=wire)
        except Unreachable:
            continue
        estimates.append(Estimate(name, trace.ticks, trace.bytes_on_links))
    return tuple(sorted(estimates, key=lambda row: (row.ticks, row.bytes_on_links, row.algorithm)))
