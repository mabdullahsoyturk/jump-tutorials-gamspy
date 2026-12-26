"""Piecewise linear approximation of x**2 with an SOS2 variable (last part of tips_and_tricks.jl)."""

import gamspy as gp

POINTS = [-1 + 0.5 * n for n in range(7)]


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, len(POINTS) + 1), description="breakpoints")
    x_point = gp.Parameter(m, "x_point", domain=i, records=list(enumerate(POINTS, start=1)))
    y_point = gp.Parameter(m, "y_point", domain=i)
    y_point[i] = gp.math.sqr(x_point[i])

    x = gp.Variable(m, "x")
    x.lo, x.up = -1, 2
    y = gp.Variable(m, "y")
    weight = gp.Variable(m, "weight", type="sos2", domain=i)
    weight.up[i] = 1
    define_x = gp.Equation(m, "define_x")
    define_x[...] = x == gp.Sum(i, x_point[i] * weight[i])
    define_y = gp.Equation(m, "define_y")
    define_y[...] = y == gp.Sum(i, y_point[i] * weight[i])
    convexity = gp.Equation(m, "convexity")
    convexity[...] = gp.Sum(i, weight[i]) == 1
    model = gp.Model(m, "pwl", equations=m.getEquations(), problem="MIP", sense="max", objective=y)
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    objective, x_best = model.objective_value, float(x.toValue())

    # The approximation at a point between two breakpoints lies on the chord, above the parabola.
    x.fx = 0.75
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": objective, "x": x_best, "y_at_0.75": model.objective_value}


if __name__ == "__main__":
    print(solve())
