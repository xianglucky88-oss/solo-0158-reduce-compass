from .packet import Packet
from .weights import scale_contribution


def begin_packets(plan, ordered):
    total_examples = sum(item.examples for item in ordered)
    maps = []
    for item in ordered:
        values = scale_contribution(item, total_examples)
        maps.append([Packet(values[chunk.start:chunk.stop], frozenset((item.rank,))) for chunk in plan.chunks])
    return maps


def complete_packets(plan, state):
    required = frozenset(range(plan.ranks))
    if any(packet.sources != required for chunks in state for packet in chunks):
        raise RuntimeError('collective ended with incomplete rank provenance')
    return tuple(tuple(value for packet in chunks for value in packet.values) for chunks in state)
