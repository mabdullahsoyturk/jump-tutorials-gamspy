"""Feasibility and integrality tolerances and problem scaling (tolerances.jl).

Upstream shows how HiGHS and SCS accept slightly wrong points. Which points are accepted depends on the solver and its
version, so this file keeps the models whose exact solution is known. The big-M model gets an objective here.
"""

import gamspy as gp


def parity_lp(n=13, eps=0.0234):
    """LP over 2^n points whose exact optimum is 1 - n * eps / 2."""
    m = gp.Container()
    size = 2**n
    i = gp.Set(m, "i", records=[f"i{k}" for k in range(size)])
    j = gp.Set(m, "j", records=[f"j{k}" for k in range(n)])
    sign = gp.Parameter(
        m,
        "sign",
        domain=[j, i],
        records=[(f"j{b}", f"i{k}", (-1) ** (k >> b & 1)) for b in range(n) for k in range(size)],
    )
    x = gp.Variable(m, "x", type="positive", domain=i)
    total = gp.Equation(m, "total")
    total[...] = gp.Sum(i, x[i]) == 1
    mean = gp.Equation(m, "mean", domain=j)
    mean[j] = gp.Sum(i, sign[j, i] * x[i]) >= 1 - eps
    model = gp.Model(m, "parity", equations=[total, mean], problem="LP", sense="min", objective=1 * x["i0"])
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value


def big_m():
    """Smallest binary y with 1 <= x <= 1e6 y: 1, although y = 1e-6 is integral within usual tolerances."""
    m = gp.Container()
    x = gp.Variable(m, "x", type="positive")
    x.lo = 1
    y = gp.Variable(m, "y", type="binary")
    link = gp.Equation(m, "link")
    link[...] = x <= 1e6 * y
    model = gp.Model(m, "big_m", equations=[link], problem="MIP", sense="min", objective=1 * y)
    model.solve(options=gp.Options(relative_optimality_gap=0))
    return model.objective_value


def capacity(unit):
    """Largest capacity with 1.78 per watt and a budget of 200 million, in watts, megawatts, or both scaled."""
    bound, cost, budget = {"W": (1e9, 1.78, 200e6), "MW": (1e3, 1.78e6, 200e6), "MW, million": (1e3, 1.78, 200)}[unit]
    m = gp.Container()
    x = gp.Variable(m, "x", type="positive")
    x.up = bound
    limit = gp.Equation(m, "limit")
    limit[...] = cost * x <= budget
    model = gp.Model(m, "capacity", equations=[limit], problem="LP", sense="max", objective=x)
    model.solve()
    return model.objective_value


def solve():
    return {
        "objective": parity_lp(),
        "big_m": big_m(),
        "capacity": [capacity(unit) for unit in ("W", "MW", "MW, million")],
    }


if __name__ == "__main__":
    print(solve())
