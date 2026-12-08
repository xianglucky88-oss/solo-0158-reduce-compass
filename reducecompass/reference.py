from math import fsum
from .weights import scale_contribution


def reference(ordered):
    denominator = sum(item.examples for item in ordered)
    inputs = [scale_contribution(item, denominator) for item in ordered]
    return tuple(fsum(values) for values in zip(*inputs))
