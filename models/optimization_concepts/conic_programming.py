"""Projection on a hyperplane (primal, dual and squared) and entropy maximization (conic_programming.ipynb).

The largest-eigenvalue example of the notebook is in conic/tips_and_tricks_semidefinite_cone.py.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).parents[2] / "data" / "conic_programming.json"
OPTIMAL = (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)


def optimum(m, name, equations, problem, sense, objective):
    model = gp.Model(m, name, equations=equations, problem=problem, sense=sense, objective=objective)
    model.solve(solver="conopt")
    assert model.status in OPTIMAL  # all problems are convex
    return model.objective_value


def projection(u0, p, q):
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, len(u0) + 1))
    u0 = gp.Parameter(m, "u0", domain=i, records=list(enumerate(u0, 1)), description="point")
    p = gp.Parameter(m, "p", domain=i, records=list(enumerate(p, 1)), description="normal vector")

    u = gp.Variable(m, "u", domain=i)
    t = gp.Variable(m, "t", type="positive")
    t.l = 1
    plane = gp.Equation(m, "plane")
    plane[...] = gp.Sum(i, u[i] * p[i]) == q
    distance = gp.Sum(i, gp.math.sqr(u[i] - u0[i]))
    cone = gp.Equation(m, "cone")
    cone[...] = distance <= gp.math.sqr(t)
    rotated = gp.Equation(m, "rotated")
    rotated[...] = distance <= t
    primal = optimum(m, "primal", [plane, cone], "QCP", "min", t)
    squared = optimum(m, "squared", [plane, rotated], "QCP", "min", t)

    # Dual: the multipliers of the cone are (1, y2) with y2 = -y1 p, and have to lie in the cone themselves.
    y1 = gp.Variable(m, "y1", type="negative")
    y2 = gp.Variable(m, "y2", domain=i)
    stationarity = gp.Equation(m, "stationarity", domain=i)
    stationarity[i] = -p[i] * y1 - y2[i] == 0
    dual_cone = gp.Equation(m, "dual_cone")
    dual_cone[...] = gp.Sum(i, gp.math.sqr(y2[i])) <= 1
    y1.l = -0.1
    dual = optimum(m, "dual", [stationarity, dual_cone], "QCP", "max", q * y1 + gp.Sum(i, u0[i] * y2[i]))
    return primal, dual, squared


def entropy(a_data, b_data):
    m = gp.Container()
    i = gp.Set(m, "i", records=[f"r{k}" for k in range(1, len(b_data) + 1)])
    j = gp.Set(m, "j", records=[f"c{k}" for k in range(1, len(a_data[0]) + 1)])
    a = gp.Parameter(
        m,
        "a",
        domain=[i, j],
        records=[(f"r{p}", f"c{q}", v) for p, r in enumerate(a_data, 1) for q, v in enumerate(r, 1)],
    )
    b = gp.Parameter(m, "b", domain=i, records=[(f"r{p}", v) for p, v in enumerate(b_data, 1)])
    x = gp.Variable(m, "x", domain=j)
    x.lo[j] = 1e-9
    x.l[j] = 1 / len(a_data[0])
    total = gp.Equation(m, "total")
    total[...] = gp.Sum(j, x[j]) == 1
    limits = gp.Equation(m, "limits", domain=i)
    limits[i] = gp.Sum(j, a[i, j] * x[j]) <= b[i]
    return optimum(m, "entropy", [total, limits], "NLP", "max", -gp.Sum(j, x[j] * gp.math.log(x[j])))


def solve():
    data = json.loads(DATA.read_text())
    primal, dual, squared = projection(data["u0"], data["p"], data["q"])
    return {
        "objective": primal,
        "projection": primal,
        "projection_dual": dual,
        "projection_squared": squared,
        "entropy": entropy(data["entropy_a"], data["entropy_b"]),
    }


if __name__ == "__main__":
    print(solve())
