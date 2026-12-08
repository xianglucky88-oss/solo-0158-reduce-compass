from .messages import Message, Phase


def ring_phases(ranks):
    for step in range(ranks - 1):
        yield Phase(f'reduce-scatter-{step}', tuple(Message(r, (r + 1) % ranks, (r - step) % ranks, True)
                                                     for r in range(ranks)))
    for step in range(ranks - 1):
        yield Phase(f'allgather-{step}', tuple(Message(r, (r + 1) % ranks, (r + 1 - step) % ranks, False)
                                                 for r in range(ranks)))
