"""Exponential, logarithm, log-sum-exp, entropy and relative entropy (second part of tips_and_tricks.jl).

The exponential cone y * exp(x / y) <= z is written with exp and log directly; all problems are convex.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).parents[2] / "data" / "conic_tips_and_tricks.json"


def solve():
    data = json.loads(DATA.read_text())
    m = gp.Container()
    results = {}

    def optimum(name, equations, sense, objective):
        model = gp.Model(m, name, equations=equations, problem="NLP", sense=sense, objective=objective)
        model.solve(solver="conopt")
        assert model.status in (gp.ModelStatus.OptimalLocal, gp.ModelStatus.OptimalGlobal)
        results[name] = model.objective_value

    x = gp.Variable(m, "x")
    z = gp.Variable(m, "z")
    exponential = gp.Equation(m, "exponential_cone")
    exponential[...] = gp.math.exp(x) <= z
    x.fx = 1.5
    optimum("exponential", [exponential], "min", z)
    x.lo, x.up = -gp.SpecialValues.POSINF, gp.SpecialValues.POSINF
    z.fx = 1.5
    optimum("logarithm", [exponential], "max", x)

    i = gp.Set(m, "i", records=range(1, 4))
    x0 = gp.Parameter(m, "x0", domain=i, records=list(enumerate(data["x0"], 1)))
    t = gp.Variable(m, "t")
    share = gp.Variable(m, "share", domain=i)
    limit = gp.Equation(m, "limit")
    limit[...] = gp.Sum(i, share[i]) <= 1
    cones = gp.Equation(m, "cones", domain=i)
    cones[i] = gp.math.exp(x0[i] - t) <= share[i]
    optimum("log_sum_exp", [limit, cones], "min", t)

    r = gp.Set(m, "r", records=[f"r{a}" for a in range(1, len(data["entropy_b"]) + 1)])
    c = gp.Set(m, "c", records=[f"c{b}" for b in range(1, len(data["entropy_a"][0]) + 1)])
    a = gp.Parameter(
        m,
        "a",
        domain=[r, c],
        records=[(f"r{p}", f"c{q}", v) for p, row in enumerate(data["entropy_a"], 1) for q, v in enumerate(row, 1)],
    )
    b = gp.Parameter(m, "b", domain=r, records=[(f"r{p}", v) for p, v in enumerate(data["entropy_b"], 1)])
    p = gp.Variable(m, "p", domain=c)
    p.lo[c] = 1e-9
    p.l[c] = 1 / len(c)
    normalize = gp.Equation(m, "normalize")
    normalize[...] = gp.Sum(c, p[c]) == 1
    inequalities = gp.Equation(m, "inequalities", domain=r)
    inequalities[r] = gp.Sum(c, a[r, c] * p[c]) <= b[r]
    optimum("entropy", [normalize, inequalities], "max", -gp.Sum(c, p[c] * gp.math.log(p[c])))

    # The relative entropy cone bounds t >= sum x log(x / 1), so maximizing -t is the same problem.
    relative = gp.Equation(m, "relative")
    relative[...] = t >= gp.Sum(c, p[c] * gp.math.log(p[c]))
    optimum("relative_entropy", [normalize, inequalities, relative], "max", -t)
    return {"objective": results["exponential"], **results}


if __name__ == "__main__":
    print(solve())
