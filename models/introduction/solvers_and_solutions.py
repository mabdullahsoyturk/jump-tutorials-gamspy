"""Choosing a solver, passing options and reading the solution status (solvers_and_solutions.ipynb).

Upstream solves the same model in the automatic, manual and direct mode of JuMP. GAMSPy has no such modes; the model
is solved with the default solver, with a named solver, and with limits instead.
"""

import gamspy as gp


def solve():
    m = gp.Container()
    x = gp.Variable(m, "x", type="positive")
    y = gp.Variable(m, "y", type="positive")
    x.up = 1
    y.up = 1
    total = gp.Equation(m, "total")
    total[...] = x + y <= 1
    model = gp.Model(m, "small", equations=[total], problem="LP", sense="max", objective=x + 2 * y)

    objectives = []
    for arguments in ({}, {"solver": "highs"}, {"options": gp.Options(time_limit=5, iteration_limit=10000)}):
        model.solve(**arguments)
        assert model.solve_status == gp.SolveStatus.NormalCompletion
        assert model.status == gp.ModelStatus.OptimalGlobal
        objectives.append(model.objective_value)
    solution = [float(x.toValue()), float(y.toValue())]

    too_much = gp.Equation(m, "too_much")
    too_much[...] = x + y >= 3
    no_solution = gp.Model(m, "no_solution", equations=[too_much], problem="LP", sense="max", objective=x + 2 * y)
    no_solution.solve()
    infeasible = no_solution.status in (gp.ModelStatus.InfeasibleGlobal, gp.ModelStatus.InfeasibleNoSolution)
    return {"objective": objectives[0], "objectives": objectives, "x": solution, "infeasible": infeasible}


if __name__ == "__main__":
    print(solve())
