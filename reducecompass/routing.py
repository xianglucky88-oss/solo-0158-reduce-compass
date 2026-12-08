from heapq import heappop, heappush


class Unreachable(ValueError):
    pass


def route(topology, sender, receiver, byte_count):
    pending = [(0, (sender,), ())]
    visited = set()
    while pending:
        ticks, path, edges = heappop(pending)
        rank = path[-1]
        if rank in visited:
            continue
        if rank == receiver:
            return edges
        visited.add(rank)
        for edge in topology.outgoing[rank]:
            if edge.receiver not in visited:
                heappush(pending, (ticks + edge.ticks(byte_count), path + (edge.receiver,), edges + (edge,)))
    raise Unreachable(f'rank {receiver} unreachable from rank {sender}')
