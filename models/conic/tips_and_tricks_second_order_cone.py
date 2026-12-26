"""Second-order cone and rotated second-order cone (first part of tips_and_tricks.jl)."""

import gamspy as gp

DATA = [1, 2, 3, 4]
TARGET = [0.45, 1.04, 1.51, 1.97]


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, 4))
    x = gp.Variable(m, "x", domain=i)
    t = gp.Variable(m, "t", type="positive")
    total = gp.Equation(m, "total")
    total[...] = gp.Sum(i, x[i]) == 1
    cone = gp.Equation(m, "cone", description="second-order cone: t >= ||x||")
    cone[...] = gp.Sum(i, gp.math.sqr(x[i])) <= gp.math.sqr(t)
    norm = gp.Model(m, "norm", equations=[total, cone], problem="QCP", sense="min", objective=t)
    norm.solve()

    k = gp.Set(m, "k", records=[f"k{a}" for a in range(1, 5)], description="observations")
    data = gp.Parameter(m, "data", domain=k, records=[(f"k{a}", v) for a, v in enumerate(DATA, 1)])
    target = gp.Parameter(m, "target", domain=k, records=[(f"k{a}", v) for a, v in enumerate(TARGET, 1)])
    theta = gp.Variable(m, "theta")
    residual = gp.Variable(m, "residual", domain=k)
    define = gp.Equation(m, "define", domain=k)
    define[k] = residual[k] == theta * data[k] - target[k]
    rotated = gp.Equation(m, "rotated", description="rotated cone: 2 * t * 0.5 >= ||residual||^2")
    rotated[...] = gp.Sum(k, gp.math.sqr(residual[k])) <= t
    least_squares = gp.Model(m, "lsq", equations=[define, rotated], problem="QCP", sense="min", objective=t)
    least_squares.solve()
    assert {norm.status, least_squares.status} <= {gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal}
    return {
        "objective": norm.objective_value,
        "x": x.toDense().tolist(),
        "least_squares": least_squares.objective_value,
        "theta": float(theta.toValue()),
    }


if __name__ == "__main__":
    print(solve())
