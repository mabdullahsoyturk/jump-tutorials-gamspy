"""Maximum cut: integer program and semidefinite relaxation (maxcut.ipynb).

GAMSPy has no semidefinite cone. The matrix Y of the relaxation is written as V V' with unit rows, so that the
relaxation is an NLP over n vectors of length n. Upstream stores each edge weight once but uses the factor 1/4 that
belongs to a symmetric matrix, so its relaxation value is half of the bound; both values are returned.
"""

import gamspy as gp

EDGES = [(1, 2), (1, 5), (2, 3), (2, 5), (3, 4), (4, 5), (4, 6)]


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, 7), description="vertices")
    j, k = gp.Alias(m, "j", i), gp.Alias(m, "k", i)
    e = gp.Set(m, "e", domain=[i, j], records=EDGES, description="edges with weight 1")

    x = gp.Variable(m, "x", type="binary", domain=i, description="side of the vertex")
    z = gp.Variable(m, "z", type="binary", domain=[i, j], description="edge is cut")
    not_both_zero = gp.Equation(m, "not_both_zero", domain=[i, j])
    not_both_zero[e[i, j]] = z[i, j] <= x[i] + x[j]
    not_both_one = gp.Equation(m, "not_both_one", domain=[i, j])
    not_both_one[e[i, j]] = z[i, j] <= 2 - x[i] - x[j]
    cut = gp.Model(
        m,
        "cut",
        equations=[not_both_zero, not_both_one],
        problem="MIP",
        sense="max",
        objective=gp.Sum(e[i, j], z[i, j]),
    )
    cut.solve(options=gp.Options(relative_optimality_gap=0))
    assert cut.status == gp.ModelStatus.OptimalGlobal

    v = gp.Variable(m, "v", domain=[i, k], description="row vectors with Y = V V'")
    v.l[i, k] = gp.math.cos(gp.Ord(i) * gp.Ord(k))
    unit = gp.Equation(m, "unit", domain=i)
    unit[i] = gp.Sum(k, gp.math.sqr(v[i, k])) == 1
    y = gp.Sum(k, v[i, k] * v[j, k])
    relaxation = gp.Model(
        m, "relaxation", equations=[unit], problem="NLP", sense="max", objective=gp.Sum(e[i, j], (1 - y) / 2)
    )
    relaxation.solve(solver="conopt")
    assert relaxation.status == gp.ModelStatus.OptimalLocal
    return {
        "objective": cut.objective_value,
        "side": [round(s) for s in x.toDense().tolist()],
        "relaxation": relaxation.objective_value,
        "relaxation_upstream": relaxation.objective_value / 2,
    }


if __name__ == "__main__":
    print(solve())
