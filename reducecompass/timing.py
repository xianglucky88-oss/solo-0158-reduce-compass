from dataclasses import dataclass
from .routing import route


@dataclass(frozen=True, slots=True)
class Transit:
    sender: int
    receiver: int
    chunk: int
    edges: tuple[tuple[int, int], ...]
    byte_count: int
    arrival: int


def schedule_phase(topology, messages, chunks, wire, byte_counts=None):
    busy_until = {}
    transits = []
    for msg in sorted(messages, key=lambda item: (item.sender, item.receiver, item.chunk)):
        if byte_counts is None:
            byte_count = wire.message_bytes(chunks[msg.chunk])
        else:
            byte_count = byte_counts[(msg.sender, msg.receiver, msg.chunk)]
        path = route(topology, msg.sender, msg.receiver, byte_count)
        now = 0
        identities = []
        for edge in path:
            key = (edge.sender, edge.receiver)
            now = max(now, busy_until.get(key, 0)) + edge.ticks(byte_count)
            busy_until[key] = now
            identities.append(key)
        transits.append(Transit(msg.sender, msg.receiver, msg.chunk, tuple(identities), byte_count, now))
    return tuple(transits)
