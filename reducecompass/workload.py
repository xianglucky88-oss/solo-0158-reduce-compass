from dataclasses import dataclass
from .selection import rank_plans
from .wire import Wire


@dataclass(frozen=True, slots=True)
class WorkloadChoice:
    width: int
    fastest: str
    ticks: int
    bytes_on_links: int


def compare_workloads(topology, widths, *, wire=Wire()):
    choices = []
    for width in widths:
        estimates = rank_plans(topology, width, wire=wire)
        if not estimates:
            raise ValueError('no feasible collective for workload')
        fastest = estimates[0]
        choices.append(WorkloadChoice(width, fastest.algorithm, fastest.ticks, fastest.bytes_on_links))
    return tuple(choices)
