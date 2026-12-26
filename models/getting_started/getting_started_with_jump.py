"""First LP, its duals, an infeasible model and a model in matrix form (getting_started_with_JuMP.jl)."""

import gamspy as gp

A = [[1, 1, 9, 5], [3, 5, 0, 8], [2, 0, 6, 13]]
B = [7, 3, 5]
C = [1, 3, 5, 2]


def first_model():
    m = gp.Container()
    x = gp.Variable(m, "x", type="positive")
    y = gp.Variable(m, "y", type="positive")
    y.up = 3
    c1 = gp.Equation(m, "c1")
    c1[...] = 6 * x + 8 * y >= 100
    c2 = gp.Equation(m, "c2")
    c2[...] = 7 * x + 12 * y >= 120
    model = gp.Model(m, "first", equations=[c1, c2], problem="LP", sense="min", objective=12 * x + 20 * y)
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    # The marginal is the change of the objective per unit of the right-hand side. JuMP's shadow_price has the
    # opposite sign because it reports the improvement of the objective when the constraint is relaxed.
    return {
        "objective": model.objective_value,
        "x": float(x.toValue()),
        "y": float(y.toValue()),
        "duals": [float(c1.toDense(column="marginal")), float(c2.toDense(column="marginal"))],
    }


def infeasible_model():
    m = gp.Container()
    x = gp.Variable(m, "x", type="positive")
    y = gp.Variable(m, "y", type="positive")
    x.up = 1
    y.up = 1
    total = gp.Equation(m, "total")
    total[...] = x + y >= 3
    model = gp.Model(m, "infeasible", equations=[total], problem="LP", sense="min", objective=12 * x + 20 * y)
    model.solve()
    return model.status in (gp.ModelStatus.InfeasibleGlobal, gp.ModelStatus.InfeasibleNoSolution)


def matrix_model():
    m = gp.Container()
    j = gp.Set(m, "j", records=range(1, 5))
    i = gp.Set(m, "i", domain=j, records=range(1, 4))
    a = gp.Parameter(m, "a", domain=[i, j], records=[(p, q, v) for p, r in enumerate(A, 1) for q, v in enumerate(r, 1)])
    b = gp.Parameter(m, "b", domain=i, records=list(enumerate(B, 1)))
    c = gp.Parameter(m, "c", domain=j, records=list(enumerate(C, 1)))
    x = gp.Variable(m, "x", type="positive", domain=j)
    con = gp.Equation(m, "con", domain=i)
    con[i] = gp.Sum(j, a[i, j] * x[j]) == b[i]
    model = gp.Model(m, "matrix", equations=[con], problem="LP", sense="min", objective=gp.Sum(j, c[j] * x[j]))
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value


def solve():
    return {**first_model(), "infeasible": infeasible_model(), "matrix_objective": matrix_model()}


if __name__ == "__main__":
    print(solve())
