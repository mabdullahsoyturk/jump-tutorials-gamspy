"""Bilevel problem whose upper level contains the optimal value of a lower-level problem (nested_problems.jl).

min x1^2 + x2^2 + V(x) with V(x) = max_y x1^2 y1 + x2^2 y2 - x1 y1^4 - 2 x2 y2^4 over a disc. Upstream registers V
with its derivatives as a user-defined function. The function inside the maximum is convex in x for every y of the disc
(y > 0), so the problem is solved here with cutting planes: the upper level keeps one constraint for each y that the
lower level returned, and the two bounds meet at the global optimum.
"""

import gamspy as gp

MAX_CUTS = 100
LOCAL = gp.ModelStatus.OptimalLocal


def solve(tolerance=1e-8):
    m = gp.Container()
    i = gp.Set(m, "i", records=["1", "2"])
    k = gp.Set(m, "k", records=[f"k{n}" for n in range(1, MAX_CUTS + 1)], description="lower-level solutions")
    active = gp.Set(m, "active", domain=k)
    weight = gp.Parameter(m, "weight", domain=i, records=[("1", 1), ("2", 2)])

    def value(x, y):
        return gp.Sum(i, gp.math.sqr(x[i]) * y - weight[i] * x[i] * gp.math.power(y, 4))

    x_fixed = gp.Parameter(m, "x_fixed", domain=i, records=[("1", 1), ("2", 1)])
    y = gp.Variable(m, "y", domain=i)
    y.l[i] = 10
    disc = gp.Equation(m, "disc")
    disc[...] = gp.Sum(i, gp.math.sqr(y[i] - 10)) <= 25
    lower = gp.Model(m, "lower", equations=[disc], problem="NLP", sense="max", objective=value(x_fixed, y[i]))

    x = gp.Variable(m, "x", type="positive", domain=i)
    x.up[i] = 1e4
    x.l[i] = 1
    y_found = gp.Parameter(m, "y_found", domain=[k, i])
    theta = gp.Variable(m, "theta", description="value of the lower level")
    cut = gp.Equation(m, "cut", domain=k)
    cut[active[k]] = theta >= value(x, y_found[k, i])
    upper = gp.Model(
        m, "upper", equations=[cut], problem="NLP", sense="min", objective=gp.Sum(i, gp.math.sqr(x[i])) + theta
    )

    best, best_x, best_y = float("inf"), None, None
    for n in range(1, MAX_CUTS + 1):
        lower.solve(solver="conopt")
        assert lower.status == LOCAL  # concave maximization, so the local optimum is global
        x_now = x_fixed.toDense()
        upper_bound = float((x_now**2).sum()) + lower.objective_value
        if upper_bound < best:
            best, best_x, best_y = upper_bound, x_now.tolist(), y.toDense().tolist()
        y_found[f"k{n}", i] = y.l[i]
        active[f"k{n}"] = True
        upper.solve(solver="conopt")
        assert upper.status == LOCAL  # convex minimization
        if best - upper.objective_value <= tolerance * abs(best):
            return {"objective": best, "x": best_x, "y": best_y, "iterations": n}
        x_fixed[i] = x.l[i]
    raise RuntimeError("cut limit reached")


if __name__ == "__main__":
    print(solve())
