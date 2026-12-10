"""Dense symmetric linear algebra for factorized curvature.

The K-FAC factors only need one input-width square and one output-width square
factorization.  No Kronecker product is ever materialized.  Time cost is cubic
in the two widths and memory stays quadratic in them.
"""
from math import hypot, isfinite


def _square(matrix, label):
    rows = tuple(tuple(row) for row in matrix)
    if not rows or any(len(row) != len(rows) for row in rows):
        raise ValueError(f'{label} must be a non-empty square matrix')
    values = tuple(tuple(float(value) for value in row) for row in rows)
    if not all(map(isfinite, (value for row in values for value in row))):
        raise ValueError(f'{label} must contain finite numbers')
    return values


def symmetric_eigen(matrix, *, sweeps=32, tolerance=1e-14):
    """Return ``(eigenvalues, eigenvectors)`` of a real symmetric matrix.

    Both tuples are indexed by eigenpair in descending eigenvalue order and
    ``eigenvectors[k]`` is a unit eigenvector.  A cyclic Jacobi sweep is used
    so the routine needs O(width**2) memory and O(width**3) work.
    """
    a = [list(row) for row in _square(matrix, 'symmetric matrix')]
    count = len(a)
    vectors = [[1.0 if i == j else 0.0 for j in range(count)] for i in range(count)]
    scale = max(1.0, max(abs(value) for row in a for value in row))
    threshold = tolerance * scale
    for _ in range(sweeps):
        off_diagonal = max((abs(a[p][q]) for p in range(count) for q in range(p + 1, count)),
                           default=0.0)
        if off_diagonal <= threshold:
            break
        for p in range(count - 1):
            for q in range(p + 1, count):
                apq = a[p][q]
                if abs(apq) <= threshold:
                    continue
                app, aqq = a[p][p], a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                if tau >= 0.0:
                    tangent = 1.0 / (tau + hypot(1.0, tau))
                else:
                    tangent = -1.0 / (-tau + hypot(1.0, tau))
                cosine = 1.0 / hypot(1.0, tangent)
                sine = tangent * cosine
                for k in range(count):
                    if k == p or k == q:
                        continue
                    akp, akq = a[k][p], a[k][q]
                    a[k][p] = a[p][k] = cosine * akp - sine * akq
                    a[k][q] = a[q][k] = sine * akp + cosine * akq
                for k in range(count):
                    vkp, vkq = vectors[k][p], vectors[k][q]
                    vectors[k][p] = cosine * vkp - sine * vkq
                    vectors[k][q] = sine * vkp + cosine * vkq
                a[p][p] = cosine * cosine * app - 2.0 * sine * cosine * apq + sine * sine * aqq
                a[q][q] = sine * sine * app + 2.0 * sine * cosine * apq + cosine * cosine * aqq
                a[p][q] = a[q][p] = 0.0
    else:
        raise ArithmeticError('symmetric eigen decomposition did not converge')
    eigenvalues = tuple(a[index][index] for index in range(count))
    eigenvectors = tuple(tuple(vectors[row][index] for row in range(count)) for index in range(count))
    order = sorted(range(count), key=lambda index: -eigenvalues[index])
    return (tuple(eigenvalues[index] for index in order),
            tuple(eigenvectors[index] for index in order))


def transpose(matrix):
    rows = tuple(tuple(row) for row in matrix)
    if not rows or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError('matrix rows must share one width')
    return tuple(tuple(row[column] for row in rows) for column in range(len(rows[0])))


def product(left, right):
    rows = tuple(tuple(row) for row in left)
    columns = tuple(tuple(row) for row in right)
    if (not rows or not columns or len(rows[0]) != len(columns)
            or any(len(row) != len(rows[0]) for row in rows)
            or any(len(row) != len(columns[0]) for row in columns)):
        raise ValueError('matrix shapes do not multiply')
    inner = len(columns)
    width = len(columns[0])
    return tuple(tuple(sum(rows[i][k] * columns[k][j] for k in range(inner))
                       for j in range(width)) for i in range(len(rows)))
