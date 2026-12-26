"""Matrix form of a disjunction and of a conditional constraint (integer_programming.ipynb).

Upstream states the constraints with random matrices and solves nothing. Small matrices and objectives are added here.
The special variable types of the notebook are in linear/tips_and_tricks_discrete.py.
"""

import gamspy as gp

A = [[4, 1, 2], [1, 5, 1], [2, 2, 6]]
B = [12, 15, 18]
C = [[1, 6, 1], [5, 1, 3], [1, 1, 2]]
D = [10, 14, 7]
BIG_M = 1000


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=["r1", "r2", "r3"])
    j = gp.Set(m, "j", records=["x1", "x2", "x3"])

    def matrix(name, values):
        records = [(f"r{p}", f"x{q}", v) for p, row in enumerate(values, 1) for q, v in enumerate(row, 1)]
        return gp.Parameter(m, name, domain=[i, j], records=records)

    def vector(name, values):
        return gp.Parameter(m, name, domain=i, records=[(f"r{p}", v) for p, v in enumerate(values, 1)])

    a, b, c, d = matrix("a", A), vector("b", B), matrix("c", C), vector("d", D)
    x = gp.Variable(m, "x", type="positive", domain=j)
    y = gp.Variable(m, "y", type="binary", description="1 if the first system has to hold")

    first = gp.Equation(m, "first", domain=i)
    first[i] = gp.Sum(j, a[i, j] * x[j]) >= y * b[i]
    second = gp.Equation(m, "second", domain=i)
    second[i] = gp.Sum(j, c[i, j] * x[j]) >= (1 - y) * d[i]
    cheapest = gp.Model(m, "cheapest", equations=[first, second], problem="MIP", sense="min", objective=gp.Sum(j, x[j]))
    conditional = gp.Equation(m, "conditional", domain=i, description="a x <= b if y = 1")
    conditional[i] = gp.Sum(j, a[i, j] * x[j]) <= b[i] + BIG_M * (1 - y)
    reward = gp.Model(
        m, "reward", equations=[conditional], problem="MIP", sense="max", objective=gp.Sum(j, x[j]) + 8 * y
    )
    x.up[j] = 4
    results = {}
    for name, model in {"disjunction": cheapest, "conditional": reward}.items():
        model.solve(options=gp.Options(relative_optimality_gap=0))
        assert model.status == gp.ModelStatus.OptimalGlobal
        results[name] = model.objective_value
        results[f"{name}_y"] = round(y.toValue())
    return {"objective": results["disjunction"], **results}


if __name__ == "__main__":
    print(solve())
