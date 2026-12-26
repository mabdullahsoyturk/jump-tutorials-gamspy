"""Assignment of persons to objects with maximum benefit (second model of network_flows.jl)."""

import gamspy as gp
import numpy as np

BENEFIT = np.array([[6, 4, 5, 0], [0, 3, 6, 0], [5, 0, 4, 3], [7, 5, 5, 5]])


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=[f"person{k}" for k in range(1, 5)])
    j = gp.Set(m, "j", records=[f"object{k}" for k in range(1, 5)])
    benefit = gp.Parameter(m, "benefit", domain=[i, j], records=BENEFIT)
    y = gp.Variable(m, "y", type="binary", domain=[i, j])
    one_object = gp.Equation(m, "one_object", domain=i)
    one_object[i] = gp.Sum(j, y[i, j]) == 1
    one_person = gp.Equation(m, "one_person", domain=j)
    one_person[j] = gp.Sum(i, y[i, j]) == 1
    model = gp.Model(
        m,
        "assignment",
        equations=[one_object, one_person],
        problem="MIP",
        sense="max",
        objective=gp.Sum((i, j), benefit[i, j] * y[i, j]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "pairs": [k for k, v in y.toDict().items() if v > 0.5]}


if __name__ == "__main__":
    print(solve())
