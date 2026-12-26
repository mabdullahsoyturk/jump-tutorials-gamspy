"""Eigenvalue, determinant and matrix norm cones (last part of tips_and_tricks.jl).

GAMSPy has no semidefinite cone. A matrix that has to be positive semidefinite is written as L L' with a lower
triangular L, and the nuclear norm uses the factorization X = U V'. The square and the triangular form of the
determinant cones are the same problem, so each is solved once.
"""

import gamspy as gp

A = [[3, 2, 4], [2, 0, 2], [4, 2, 3]]
X_DET = [[2, 1], [1, 3]]
X_NORM = [[1, 2, 3], [4, 5, 6]]
U = 0.5


def matrix(m, name, i, j, values):
    rows, columns = i.toList(), j.toList()
    records = [(rows[a], columns[b], v) for a, row in enumerate(values) for b, v in enumerate(row)]
    return gp.Parameter(m, name, domain=[i, j], records=records)


def optimum(m, name, equations, sense, objective, options=None):
    model = gp.Model(m, name, equations=equations, problem="NLP", sense=sense, objective=objective)
    model.solve(solver="conopt", options=options)
    assert model.status in (gp.ModelStatus.OptimalLocal, gp.ModelStatus.OptimalGlobal)
    return model.objective_value


def triangular_factor(m, i, j):
    low = gp.Variable(m, "low", domain=[i, j], description="lower triangular factor")
    low.fx[i, j].where[gp.Ord(j) > gp.Ord(i)] = 0
    low.lo[i, i] = 0
    low.l[i, j].where[gp.Ord(j) <= gp.Ord(i)] = 1
    return low


def largest_eigenvalue():
    """Smallest t for which t I - A is positive semidefinite."""
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, 4))
    j, r = gp.Alias(m, "j", i), gp.Alias(m, "r", i)
    a = matrix(m, "a", i, j, A)
    low = triangular_factor(m, i, j)
    t = gp.Variable(m, "t")
    psd = gp.Equation(m, "psd", domain=[i, j])
    psd[i, j].where[gp.Ord(j) <= gp.Ord(i)] = t.where[gp.Ord(i) == gp.Ord(j)] - a[i, j] == gp.Sum(
        r, low[i, r] * low[j, r]
    )
    return optimum(m, "eigenvalue", [psd], "min", t)


def determinants():
    """Root of the determinant, and u log det(X / u), from the diagonal of the Cholesky factor."""
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, 3))
    j, r = gp.Alias(m, "j", i), gp.Alias(m, "r", i)
    x = matrix(m, "x", i, j, X_DET)
    low = triangular_factor(m, i, j)
    low.lo[i, i] = 1e-3
    factor = gp.Equation(m, "factor", domain=[i, j])
    factor[i, j].where[gp.Ord(j) <= gp.Ord(i)] = x[i, j] == gp.Sum(r, low[i, r] * low[j, r])
    root = optimum(m, "root_det", [factor], "max", gp.Product(i, gp.math.power(low[i, i], 2 / len(X_DET))))
    log = optimum(m, "log_det", [factor], "max", U * gp.Sum(i, 2 * gp.math.log(low[i, i]) - gp.math.log(U)))
    return root, log


def matrix_norms():
    """Nuclear norm (sum of singular values) and spectral norm (largest singular value)."""
    m = gp.Container()
    j = gp.Set(m, "j", records=range(1, 4))
    i = gp.Set(m, "i", domain=j, records=range(1, 3))
    x = matrix(m, "x", i, j, X_NORM)
    k, r = gp.Alias(m, "k", i), gp.Alias(m, "r", i)

    left = gp.Variable(m, "left", domain=[i, r])
    right = gp.Variable(m, "right", domain=[j, r])
    left.l[i, r] = gp.Ord(i) / gp.Ord(r)
    right.l[j, r] = 1 / (gp.Ord(j) + gp.Ord(r))
    product = gp.Equation(m, "product", domain=[i, j])
    product[i, j] = x[i, j] == gp.Sum(r, left[i, r] * right[j, r])
    squares = gp.Sum([i, r], gp.math.sqr(left[i, r])) + gp.Sum([j, r], gp.math.sqr(right[j, r]))
    nuclear = optimum(m, "nuclear", [product], "min", squares / 2)

    t = gp.Variable(m, "t", type="positive")
    t.l = 10
    low = triangular_factor(m, i, k)
    psd = gp.Equation(m, "psd", domain=[i, k], description="t^2 I - X X' = L L'")
    psd[i, k].where[gp.Ord(k) <= gp.Ord(i)] = gp.math.sqr(t).where[gp.Ord(i) == gp.Ord(k)] - gp.Sum(
        j, x[i, j] * x[k, j]
    ) == gp.Sum(r, low[i, r] * low[k, r])
    spectral = optimum(m, "spectral", [psd], "min", t)
    return nuclear, spectral


def solve():
    eigenvalue = largest_eigenvalue()
    root_det, log_det = determinants()
    nuclear, spectral = matrix_norms()
    return {
        "objective": eigenvalue,
        "largest_eigenvalue": eigenvalue,
        "root_det": root_det,
        "log_det": log_det,
        "nuclear_norm": nuclear,
        "spectral_norm": spectral,
    }


if __name__ == "__main__":
    print(solve())
