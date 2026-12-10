"""Centralized weighted K-FAC factors and their uniform damped action.

For a linear layer with weight ``(out, in)`` the curvature is factored as

    K = B (x) A,        A = sum_s w_s a_s a_s^T / sum_s w_s
                        B = sum_s w_s b_s b_s^T / sum_s w_s

i.e. the full-batch, uncentered second moments of the activation stream and of
the backward stream.  The same damping ``d > 0`` is added to every diagonal
element of the whole curvature, ``K + d I``.  Because the factors are
diagonalized separately, this shift never requires the ``(in * out)**2``
curvature to be formed: the extra memory is only ``in**2 + out**2``.

The right-hand side is the same batch's sample-weighted mean gradient
``G = sum_s w_s b_s a_s^T / sum_s w_s``, so the update direction ``U`` solves

    (K + d I) U = G.

``U`` is laid out row-major as ``out`` rows of ``inputs`` entries.
"""
from dataclasses import dataclass
from math import fsum, isfinite

from .linalg import product, symmetric_eigen, transpose
from .linear import LinearShape


def _check_damping(damping):
    if type(damping) is not int and type(damping) is not float:
        raise ValueError('damping must be a real number')
    damping = float(damping)
    if not isfinite(damping) or damping < 0.0:
        raise ValueError('damping must be finite and nonnegative')
    return damping


def _square(matrix, size, label):
    rows = tuple(tuple(float(value) for value in row) for row in matrix)
    if len(rows) != size or any(len(row) != size for row in rows):
        raise ValueError(f'{label} must be {size} by {size}')
    if not all(map(isfinite, (value for row in rows for value in row))):
        raise ValueError(f'{label} must contain finite numbers')
    return rows


@dataclass(frozen=True, slots=True)
class CurvatureFactors:
    """The two global-batch uncentered second moments of a linear layer."""

    shape: LinearShape
    input_factor: tuple[tuple[float, ...], ...]
    output_factor: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        if not isinstance(self.shape, LinearShape):
            raise ValueError('curvature factors need a linear shape')
        object.__setattr__(self, 'input_factor',
                           _square(self.input_factor, self.shape.inputs, 'input factor'))
        object.__setattr__(self, 'output_factor',
                           _square(self.output_factor, self.shape.outputs, 'output factor'))

    @property
    def extra_memory(self):
        """Curvature state beyond the model-sized gradient: ``in**2 + out**2``."""
        return self.shape.inputs ** 2 + self.shape.outputs ** 2

    @property
    def flat_input(self):
        return tuple(value for row in self.input_factor for value in row)

    @property
    def flat_output(self):
        return tuple(value for row in self.output_factor for value in row)

    @property
    def flat_width(self):
        return self.shape.inputs ** 2 + self.shape.outputs ** 2


def curvature_factors(ordered):
    """Accumulate the global weighted uncentered second moments of both streams."""
    if not ordered:
        raise ValueError('a curvature needs at least one contribution')
    shape = ordered[0].shape
    reduced = tuple(sum(values) for values in zip(*(local_statistics(item) for item in ordered)))
    return factors_from_statistics(shape, reduced)


def local_statistics(item):
    """One rank's raw, unnormalised moment sums plus its effective weight.

    The flat layout is ``(input moment, output moment, weighted gradient,
    effective weight)`` and its width depends only on the layer shape.
    """
    shape = item.shape
    local = dict(item.weights)
    inputs = [[0.0] * shape.inputs for _ in range(shape.inputs)]
    outputs = [[0.0] * shape.outputs for _ in range(shape.outputs)]
    gradient = [[0.0] * shape.inputs for _ in range(shape.outputs)]
    total = 0.0
    paired = {signal.identity: signal for signal in item.backwards}
    for signal in item.activations:
        weight = local[signal.identity]
        total += weight
        activation = signal.values
        backward = paired[signal.identity].values
        for i in range(shape.inputs):
            scaled = weight * activation[i]
            for j in range(i, shape.inputs):
                inputs[i][j] += scaled * activation[j]
            for o in range(shape.outputs):
                gradient[o][i] += (weight * backward[o]) * activation[i]
        for o in range(shape.outputs):
            scaled = weight * backward[o]
            for p in range(o, shape.outputs):
                outputs[o][p] += scaled * backward[p]
    for i in range(shape.inputs):
        for j in range(i):
            inputs[i][j] = inputs[j][i]
    for i in range(shape.outputs):
        for j in range(i):
            outputs[i][j] = outputs[j][i]
    return (tuple(value for row in inputs for value in row)
            + tuple(value for row in outputs for value in row)
            + tuple(value for row in gradient for value in row)
            + (total,))


def statistics_width(shape):
    """Communication width of one rank's statistics, independent of row count."""
    return shape.inputs ** 2 + shape.outputs ** 2 + shape.inputs * shape.outputs + 1


def factors_from_statistics(shape, flat):
    """Normalise the centrally reduced raw statistics into curvature factors."""
    width = statistics_width(shape)
    if len(flat) != width:
        raise ValueError('reduced statistics width does not match the linear shape')
    values = tuple(float(value) for value in flat)
    if not all(map(isfinite, values)):
        raise ValueError('reduced statistics must contain finite numbers')
    total = values[-1]
    if total <= 0.0:
        raise ValueError('a curvature needs a positive effective sample weight')
    start = 0
    ends = (shape.inputs ** 2, shape.inputs ** 2 + shape.outputs ** 2,
            width - 1)
    input_flat = values[start:ends[0]]
    output_flat = values[ends[0]:ends[1]]
    input_factor = tuple(tuple(value / total for value in input_flat[i * shape.inputs:(i + 1) * shape.inputs])
                         for i in range(shape.inputs))
    output_factor = tuple(tuple(value / total for value in output_flat[o * shape.outputs:(o + 1) * shape.outputs])
                          for o in range(shape.outputs))
    return CurvatureFactors(shape, input_factor, output_factor)


def gradient_from_statistics(shape, flat):
    """The centrally reduced weighted mean gradient in row-major ``(out, in)``."""
    width = statistics_width(shape)
    if len(flat) != width:
        raise ValueError('reduced statistics width does not match the linear shape')
    total = float(flat[-1])
    if total <= 0.0:
        raise ValueError('a gradient needs a positive effective sample weight')
    start = shape.inputs ** 2 + shape.outputs ** 2
    values = tuple(float(flat[start:width - 1][index]) / total
                   for index in range(shape.inputs * shape.outputs))
    return values


def weighted_mean_gradient(ordered):
    """The same batch's sample-weighted mean gradient as ``out`` by ``in`` rows."""
    if not ordered:
        raise ValueError('a gradient needs at least one contribution')
    shape = ordered[0].shape
    total = fsum(weight for item in ordered for _, weight in item.weights)
    if total <= 0.0:
        raise ValueError('a gradient needs a positive effective sample weight')
    rows = [[0.0] * shape.inputs for _ in range(shape.outputs)]
    for item in ordered:
        local = dict(item.weights)
        paired = {signal.identity: signal for signal in item.backwards}
        for signal in item.activations:
            weight = local[signal.identity] / total
            backward = paired[signal.identity]
            for o in range(shape.outputs):
                scaled = weight * backward.values[o]
                for i in range(shape.inputs):
                    rows[o][i] += scaled * signal.values[i]
    return tuple(tuple(row) for row in rows)


def _rows(factors, flat, label):
    if len(flat) != factors.shape.inputs * factors.shape.outputs:
        raise ValueError(f'{label} width does not match the linear layer')
    values = tuple(float(value) for value in flat)
    if not all(map(isfinite, values)):
        raise ValueError(f'{label} must contain finite numbers')
    width = factors.shape.inputs
    return tuple(tuple(values[o * width:(o + 1) * width]) for o in range(factors.shape.outputs))


def _basis(factors):
    input_values, input_vectors = symmetric_eigen(factors.input_factor)
    output_values, output_vectors = symmetric_eigen(factors.output_factor)
    # Rows of the matrices below are indexed by the layer's own axes; columns
    # index eigenpairs.  ``product`` therefore moves between the two bases.
    input_basis = tuple(tuple(input_vectors[k][i] for k in range(factors.shape.inputs))
                        for i in range(factors.shape.inputs))
    output_basis = tuple(tuple(output_vectors[k][o] for k in range(factors.shape.outputs))
                         for o in range(factors.shape.outputs))
    return input_values, input_basis, output_values, output_basis


def _in_basis(factors, rows):
    input_values, input_basis, output_values, output_basis = _basis(factors)
    return (input_values, input_basis, output_values, output_basis,
            product(product(transpose(output_basis), rows), input_basis))


def _out_basis(factors, transformed_coefficients):
    input_values, input_basis, output_values, output_basis, transformed = transformed_coefficients
    return product(output_basis, product(transformed, transpose(input_basis)))


def _flat(rows):
    return tuple(value for row in rows for value in row)


def applied_curvature(factors, flat, damping):
    """Apply ``K + d I`` to a flat update, with uniform diagonal damping ``d``."""
    damping = _check_damping(damping)
    state = _in_basis(factors, _rows(factors, flat, 'update'))
    input_values, _, output_values, _, transformed = state
    shifted = tuple(tuple((output_values[k] * input_values[l] + damping) * transformed[k][l]
                          for l in range(factors.shape.inputs))
                    for k in range(factors.shape.outputs))
    return _flat(_out_basis(factors, state[:4] + (shifted,)))


def damped_update_direction(factors, flat, damping):
    """Solve ``(K + d I) U = G`` for the flat weighted mean gradient ``G``."""
    damping = _check_damping(damping)
    state = _in_basis(factors, _rows(factors, flat, 'gradient'))
    input_values, _, output_values, _, transformed = state
    denominators = tuple(tuple(output_values[k] * input_values[l] + damping
                               for l in range(factors.shape.inputs))
                         for k in range(factors.shape.outputs))
    if any(value <= 0.0 for row in denominators for value in row):
        raise ArithmeticError('damped curvature is not positive definite')
    solved = tuple(tuple(transformed[k][l] / denominators[k][l]
                         for l in range(factors.shape.inputs))
                   for k in range(factors.shape.outputs))
    return _flat(_out_basis(factors, state[:4] + (solved,)))


def direction_residual(factors, direction, gradient, damping):
    """Largest element of ``|(K + d I) U - G|`` for the returned direction."""
    applied = applied_curvature(factors, direction, damping)
    if len(applied) != len(gradient):
        raise ValueError('direction and gradient widths disagree')
    return max((abs(a - b) for a, b in zip(applied, gradient, strict=True)), default=0.0)


def linear_direction(ordered, damping):
    """Factor, damp and solve entirely from already-collected contributions."""
    if not ordered:
        raise ValueError('a damped direction needs at least one contribution')
    factors = curvature_factors(ordered)
    gradient = weighted_mean_gradient(ordered)
    direction = damped_update_direction(factors, _flat(gradient), damping)
    return factors, _flat(gradient), direction
