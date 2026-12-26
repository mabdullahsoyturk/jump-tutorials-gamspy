"""Sudoku as a binary program and with all-different constraints (sudoku.jl).

The second formulation uses one integer variable per cell. The all-different constraint is linked to binary
variables, which is also what JuMP does when the solver has no such constraint.
"""

import gamspy as gp

GIVEN = [
    [5, 3, 0, 0, 7, 0, 0, 0, 0],
    [6, 0, 0, 1, 9, 5, 0, 0, 0],
    [0, 9, 8, 0, 0, 0, 0, 6, 0],
    [8, 0, 0, 0, 6, 0, 0, 0, 3],
    [4, 0, 0, 8, 0, 3, 0, 0, 1],
    [7, 0, 0, 0, 2, 0, 0, 0, 6],
    [0, 6, 0, 0, 0, 0, 2, 8, 0],
    [0, 0, 0, 4, 1, 9, 0, 0, 5],
    [0, 0, 0, 0, 8, 0, 0, 7, 9],
]
DIGITS = range(1, 10)


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=DIGITS, description="rows")
    j = gp.Set(m, "j", records=DIGITS, description="columns")
    k = gp.Set(m, "k", records=DIGITS, description="digits")
    b = gp.Set(m, "b", records=DIGITS, description="3x3 blocks")
    block = gp.Set(
        m,
        "block",
        domain=[b, i, j],
        records=[((r - 1) // 3 * 3 + (c - 1) // 3 + 1, r, c) for r in DIGITS for c in DIGITS],
    )
    given = gp.Parameter(
        m, "given", domain=[i, j], records=[(r, c, GIVEN[r - 1][c - 1]) for r in DIGITS for c in DIGITS]
    )

    x = gp.Variable(m, "x", type="binary", domain=[i, j, k], description="1 if cell (i,j) has digit k")
    one_digit = gp.Equation(m, "one_digit", domain=[i, j])
    one_digit[i, j] = gp.Sum(k, x[i, j, k]) == 1
    in_row = gp.Equation(m, "in_row", domain=[i, k])
    in_row[i, k] = gp.Sum(j, x[i, j, k]) == 1
    in_column = gp.Equation(m, "in_column", domain=[j, k])
    in_column[j, k] = gp.Sum(i, x[i, j, k]) == 1
    in_block = gp.Equation(m, "in_block", domain=[b, k])
    in_block[b, k] = gp.Sum(block[b, i, j], x[i, j, k]) == 1
    rules = [one_digit, in_row, in_column, in_block]

    # Binary formulation: the given digits fix binary variables.
    x.fx[i, j, k].where[given[i, j] == k.val] = 1
    sudoku = gp.Model(m, "sudoku", equations=rules, problem="MIP", sense="feasibility")
    sudoku.solve()
    assert sudoku.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    grid = [[0] * 9 for _ in DIGITS]
    for (r, c, digit), value in x.toDict().items():
        if value > 0.5:
            grid[int(r) - 1][int(c) - 1] = int(digit)

    # All-different formulation: the given digits fix the integer cell variables.
    x.lo[i, j, k] = 0
    cell = gp.Variable(m, "cell", type="integer", domain=[i, j], description="digit of the cell")
    cell.lo[i, j] = 1
    cell.up[i, j] = 9
    cell.fx[i, j].where[given[i, j]] = given[i, j]
    link = gp.Equation(m, "link", domain=[i, j])
    link[i, j] = cell[i, j] == gp.Sum(k, k.val * x[i, j, k])
    alldifferent = gp.Model(m, "alldifferent", equations=[*rules, link], problem="MIP", sense="feasibility")
    alldifferent.solve()
    assert alldifferent.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    values = cell.toDict()
    return {"grid": grid, "alldifferent_grid": [[round(values[str(r), str(c)]) for c in DIGITS] for r in DIGITS]}


if __name__ == "__main__":
    print(solve())
