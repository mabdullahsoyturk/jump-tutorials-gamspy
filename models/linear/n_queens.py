"""N-queens problem for a board of size 8 (n-queens.jl)."""

import gamspy as gp

N = 8


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, N + 1), description="rows")
    j = gp.Alias(m, "j", i)
    d = gp.Set(m, "d", records=range(2, 2 * N + 1), description="diagonals")
    x = gp.Variable(m, "x", type="binary", domain=[i, j], description="1 if a queen is on the square")

    rows = gp.Equation(m, "rows", domain=i)
    rows[i] = gp.Sum(j, x[i, j]) == 1
    columns = gp.Equation(m, "columns", domain=j)
    columns[j] = gp.Sum(i, x[i, j]) == 1
    diagonals = gp.Equation(m, "diagonals", domain=d)
    diagonals[d] = gp.Sum((i, j), x[i, j].where[gp.Ord(i) - gp.Ord(j) + N == d.val]) <= 1
    antidiagonals = gp.Equation(m, "antidiagonals", domain=d)
    antidiagonals[d] = gp.Sum((i, j), x[i, j].where[gp.Ord(i) + gp.Ord(j) == d.val]) <= 1

    # A pure feasibility problem: the model has no objective.
    model = gp.Model(m, "queens", equations=m.getEquations(), problem="MIP", sense="feasibility")
    model.solve()
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    queens = [(int(r), int(c)) for (r, c), value in x.toDict().items() if value > 0.5]
    return {
        "queens": len(queens),
        "rows": len({r for r, _ in queens}),
        "columns": len({c for _, c in queens}),
        "diagonals": len({r - c for r, c in queens}),
        "antidiagonals": len({r + c for r, c in queens}),
        "solution": queens,
    }


if __name__ == "__main__":
    print(solve())
