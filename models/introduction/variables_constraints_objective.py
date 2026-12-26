"""Objective functions in scalar and in vector form (variables_constraints_objective.ipynb).

The other cells of the notebook only declare variables and constraints and solve nothing.
"""

import gamspy as gp

A = [[1, 1, 9, 5], [3, 5, 0, 8], [2, 0, 6, 13]]
B = [7, 3, 5]
C = [1, 3, 5, 2]


def solve():
    m = gp.Container()
    x = gp.Variable(m, "x", type="positive")
    y = gp.Variable(m, "y", type="positive")
    scalar = gp.Model(m, "sum_model", equations=[], problem="LP", sense="min", objective=x + y)
    scalar.solve()

    j = gp.Set(m, "j", records=range(1, 5))
    i = gp.Set(m, "i", domain=j, records=range(1, 4))
    a = gp.Parameter(m, "a", domain=[i, j], records=[(p, q, v) for p, r in enumerate(A, 1) for q, v in enumerate(r, 1)])
    b = gp.Parameter(m, "b", domain=i, records=list(enumerate(B, 1)))
    c = gp.Parameter(m, "c", domain=j, records=list(enumerate(C, 1)))
    z = gp.Variable(m, "z", type="positive", domain=j)
    con = gp.Equation(m, "con", domain=i)
    con[i] = gp.Sum(j, a[i, j] * z[j]) == b[i]
    vector = gp.Model(m, "vector_model", equations=[con], problem="LP", sense="min", objective=gp.Sum(j, c[j] * z[j]))
    vector.solve()
    assert scalar.status == vector.status == gp.ModelStatus.OptimalGlobal
    return {"objective": vector.objective_value, "scalar_objective": scalar.objective_value}


if __name__ == "__main__":
    print(solve())
