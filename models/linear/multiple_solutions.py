"""All symmetric number squares, found one by one with no-good cuts (multiple_solutions.jl).

The upstream model collects the solutions with the solution pool of Gurobi. Here every solution is cut off after it
was found, until the model is infeasible. The all-different constraint is linked to binary variables.
"""

import gamspy as gp

N = 4


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, N + 1), description="rows")
    j = gp.Alias(m, "j", i)
    k = gp.Set(m, "k", records=range(10), description="digits")
    s = gp.Set(m, "s", records=range(1, 101), description="solutions")
    found = gp.Set(m, "found", domain=s, description="solutions found so far")
    upper = gp.Set(m, "upper", domain=[i, j], description="upper triangle")
    upper[i, j] = gp.Ord(i) <= gp.Ord(j)
    place = gp.Parameter(m, "place", domain=j, description="place value of the column")
    place[j] = gp.math.power(10, gp.Card(j) - gp.Ord(j))
    known = gp.Parameter(m, "known", domain=[s, i, j, k], description="1 if the solution has digit k in cell (i,j)")

    digit = gp.Variable(m, "digit", type="integer", domain=[i, j])
    digit.up[i, j] = 9
    digit.lo["1", j] = 1  # the first row equals the first column, which has no zero
    x = gp.Variable(m, "x", type="binary", domain=[i, j, k], description="1 if the cell has digit k")

    link = gp.Equation(m, "link", domain=[i, j])
    link[upper[i, j]] = digit[i, j] == gp.Sum(k, k.val * x[i, j, k])
    one_digit = gp.Equation(m, "one_digit", domain=[i, j])
    one_digit[upper[i, j]] = gp.Sum(k, x[i, j, k]) == 1
    all_different = gp.Equation(m, "all_different", domain=k)
    all_different[k] = gp.Sum(upper[i, j], x[i, j, k]) <= 1
    symmetric = gp.Equation(m, "symmetric", domain=[i, j])
    symmetric[i, j].where[gp.Ord(i) > gp.Ord(j)] = digit[i, j] == digit[j, i]
    total = gp.Equation(m, "total", description="the first three rows sum to the last row")
    total[...] = gp.Sum((i, j), gp.Number(1).where[gp.Ord(i) < N] * place[j] * digit[i, j]) == gp.Sum(
        j, place[j] * digit[str(N), j]
    )
    exclude = gp.Equation(m, "exclude", domain=s, description="no-good cuts")
    exclude[found[s]] = gp.Sum((upper[i, j], k), known[s, i, j, k] * x[i, j, k]) <= gp.Card(upper) - 1

    model = gp.Model(m, "squares", equations=m.getEquations(), problem="MIP", sense="feasibility")
    solutions = []
    while True:
        model.solve()
        if model.status not in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer):
            break
        values = digit.toDict()
        square = [[round(values[str(r), str(c)]) for c in range(1, N + 1)] for r in range(1, N + 1)]
        solutions.append(square)
        label = str(len(solutions))
        found[label] = True
        known[label, i, j, k].where[upper[i, j]] = gp.math.Round(x.l[i, j, k])
    assert model.status in (gp.ModelStatus.IntegerInfeasible, gp.ModelStatus.InfeasibleNoSolution)
    return {"count": len(solutions), "solutions": sorted(solutions)}


if __name__ == "__main__":
    print(solve())
