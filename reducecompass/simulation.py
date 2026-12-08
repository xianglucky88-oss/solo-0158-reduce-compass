from .timing import schedule_phase
from .trace import PhaseTrace, Trace
from .wire import Wire


def simulate(plan, topology, *, wire=Wire()):
    if plan.ranks != topology.ranks:
        raise ValueError('collective and topology have different rank counts')
    return Trace(tuple(PhaseTrace(phase.name, schedule_phase(topology, phase.messages, plan.chunks, wire))
                       for phase in plan.phases))
