from .comparison import compare
from .membership import ordered_contributions
from .payloads import begin_packets, complete_packets
from .plan import plan_for
from .reference import reference
from .result import Result
from .simulation import simulate
from .transfer import transfer_phase
from .wire import Wire


def reduce(contributions, topology, revision, *, algorithm='ring', wire=Wire(), atol=1e-12, rtol=1e-10):
    ordered = ordered_contributions(contributions, topology.ranks, revision)
    schema = ordered[0].schema
    plan = plan_for(algorithm, topology.ranks, schema.width)
    trace = simulate(plan, topology, wire=wire)
    packets = begin_packets(plan, ordered)
    for phase in plan.phases:
        transfer_phase(packets, phase)
    outputs = complete_packets(plan, packets)
    agreement = compare(outputs, reference(ordered), atol=atol, rtol=rtol)
    return Result(revision, schema, algorithm, outputs, sum(item.examples for item in ordered), agreement, trace)
