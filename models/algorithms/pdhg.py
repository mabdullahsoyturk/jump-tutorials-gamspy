"""The small LP solved in the PDHG tutorial, in standard form and as a modeler writes it (pdhg.jl).

The tutorial implements a first-order LP solver and connects it to JuMP. The solver interface has no counterpart in
GAMSPy; the three LPs that the tutorial passes to it are translated.
"""

import gamspy as gp
import numpy as np

A = np.array([[0.0, -1.0, -1.0, 0.0, 0.0], [6.0, 8.0, 0.0, -1.0, 0.0], [7.0, 12.0, 0.0, 0.0, -1.0]])
B = np.array([-3.0, 100.0, 120.0])
C = np.array([12.0, 20.0, 0.0, 0.0, 0.0])


def solve():
    m = gp.Container()
    j = gp.Set(m, "j", records=range(1, 6), description="columns")
    i = gp.Set(m, "i", records=range(1, 4), description="rows")
    a = gp.Parameter(m, "a", domain=[i, j], records=A)
    b = gp.Parameter(m, "b", domain=i, records=B)
    c = gp.Parameter(m, "c", domain=j, records=C)
    x = gp.Variable(m, "x", type="positive", domain=j)
    rows = gp.Equation(m, "rows", domain=i)
    rows[i] = gp.Sum(j, a[i, j] * x[j]) == b[i]
    cost = gp.Sum(j, c[j] * x[j])
    results = {}

    standard = gp.Model(m, "standard", equations=[rows], problem="LP", sense="min", objective=cost)
    standard.solve()
    assert standard.status == gp.ModelStatus.OptimalGlobal
    results["objective"] = standard.objective_value
    results["x"] = list(x.toDict().values())

    maximize = gp.Model(m, "maximize", equations=[rows], problem="LP", sense="max", objective=-cost)
    maximize.solve()
    assert maximize.status == gp.ModelStatus.OptimalGlobal
    results["maximize"] = maximize.objective_value

    # The same problem with inequalities and a bound.
    u = gp.Variable(m, "u", type="positive")
    v = gp.Variable(m, "v", type="positive")
    v.up = 3
    c1 = gp.Equation(m, "c1")
    c1[...] = 6 * u + 8 * v >= 100
    c2 = gp.Equation(m, "c2")
    c2[...] = 7 * u + 12 * v >= 120
    modeler = gp.Model(m, "modeler", equations=[c1, c2], problem="LP", sense="min", objective=12 * u + 20 * v)
    modeler.solve()
    assert modeler.status == gp.ModelStatus.OptimalGlobal
    results["inequalities"] = modeler.objective_value
    return results


if __name__ == "__main__":
    print(solve())
