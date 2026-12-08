from dataclasses import dataclass
from math import isclose, isfinite


@dataclass(frozen=True, slots=True)
class Agreement:
    max_absolute_error: float
    within_tolerance: bool


def compare(outputs, trusted, *, atol, rtol):
    if min(atol, rtol) < 0 or not isfinite(atol) or not isfinite(rtol):
        raise ValueError('tolerances must be finite and nonnegative')
    errors = []
    agrees = True
    for output in outputs:
        for actual, expected in zip(output, trusted, strict=True):
            errors.append(abs(actual - expected))
            agrees &= isclose(actual, expected, abs_tol=atol, rel_tol=rtol)
    return Agreement(max(errors, default=0.0), agrees)
