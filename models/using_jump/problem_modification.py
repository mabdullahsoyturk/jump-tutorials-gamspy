"""Changing bounds, coefficients and the objective of an existing model (problem_modification.ipynb).

Upstream modifies the models without solving them. Here every state is solved, so that the effect is visible; the
objectives of the first two parts are added for this purpose.
"""

import gamspy as gp

INF = gp.SpecialValues.POSINF


def solve():
    m = gp.Container()
    results = {}

    def optimum(model):
        model.solve()
        assert model.status == gp.ModelStatus.OptimalGlobal
        return model.objective_value

    # Variable bounds: set, change, fix and free again.
    x = gp.Variable(m, "x")
    smallest_x = gp.Model(m, "smallest_x", equations=[], problem="LP", sense="min", objective=1 * x)
    bounds = []
    for lower, upper in ((3, INF), (2, INF), (5, 5), (-7, INF)):
        x.lo, x.up = lower, upper
        bounds.append(optimum(smallest_x))
    results["smallest_x"] = bounds

    # Constraint coefficient: a parameter in the equation is changed between two solves, then the row is dropped.
    x.lo = 0
    coefficient = gp.Parameter(m, "coefficient", records=2)
    con = gp.Equation(m, "con")
    con[...] = coefficient * x <= 1
    largest_x = gp.Model(m, "largest_x", equations=[con], problem="LP", sense="max", objective=1 * x)
    results["largest_x"] = [optimum(largest_x)]
    coefficient[...] = 3
    results["largest_x"].append(optimum(largest_x))
    x.up = 10
    without_con = gp.Model(m, "without_con", equations=[], problem="LP", sense="max", objective=1 * x)
    results["largest_x"].append(optimum(without_con))

    # Objective: new function and new sense, for 0 <= x <= 10.
    results["objectives"] = [
        optimum(gp.Model(m, name, equations=[], problem="LP", sense=sense, objective=objective))
        for name, sense, objective in (
            ("min_7x", "min", 7 * x + 4),
            ("max_8x", "max", 8 * x + 3),
            ("max_5x", "max", 5 * x + 11),
            ("min_5x", "min", 5 * x + 11),
        )
    ]
    return {"objective": results["objectives"][-1], **results}


if __name__ == "__main__":
    print(solve())
