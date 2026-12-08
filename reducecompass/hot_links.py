from collections import Counter


def hot_links(trace):
    traffic = Counter()
    for phase in trace.phases:
        for transit in phase.transits:
            for link in transit.edges:
                traffic[link] += transit.byte_count
    return tuple(sorted(traffic.items(), key=lambda item: (-item[1], item[0])))
