from math import isfinite


def scale_contribution(item, total_examples):
    weight = item.examples / total_examples
    return tuple(weight * value for value in item.values)


def merge_values(left, right):
    result = tuple(a + b for a, b in zip(left, right, strict=True))
    if not all(map(isfinite, result)):
        raise ArithmeticError('weighted reduction overflowed')
    return result
