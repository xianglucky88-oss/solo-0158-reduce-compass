from .messages import Message, Phase


def tree_phases(ranks):
    strides = []
    stride = 1
    while stride < ranks:
        strides.append(stride)
        edges = [(r + stride, r) for r in range(0, ranks - stride, 2 * stride)]
        yield Phase(f'tree-reduce-{stride}', tuple(Message(a, b, 0, True) for a, b in edges))
        stride *= 2
    for stride in reversed(strides):
        edges = [(r, r + stride) for r in range(0, ranks - stride, 2 * stride)]
        yield Phase(f'tree-broadcast-{stride}', tuple(Message(a, b, 0, False) for a, b in edges))
