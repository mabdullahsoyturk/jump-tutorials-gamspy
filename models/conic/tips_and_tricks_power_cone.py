"""Power cone, p-norm and geometric mean (third part of tips_and_tricks.jl)."""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).parents[2] / "data" / "conic_tips_and_tricks.json"
P = 4


def solve():
    x_data = json.loads(DATA.read_text())["p_norm_x"]
    m = gp.Container()
    results = {}

    def optimum(name, equations, sense, objective):
        model = gp.Model(m, f"{name}_model", equations=equations, problem="NLP", sense=sense, objective=objective)
        model.solve(solver="conopt")
        assert model.status in (gp.ModelStatus.OptimalLocal, gp.ModelStatus.OptimalGlobal)
        results[name] = model.objective_value

    t = gp.Variable(m, "t", type="positive")
    x = gp.Variable(m, "x")
    x.lo = 1.5
    cube = gp.Equation(m, "cube", description="power cone with exponent 1/3 and second entry 1")
    cube[...] = t >= gp.math.power(x, 3)
    optimum("power", [cube], "min", t)

    i = gp.Set(m, "i", records=[f"i{k}" for k in range(1, len(x_data) + 1)])
    given = gp.Parameter(m, "given", domain=i, records=[(f"i{k}", v) for k, v in enumerate(x_data, 1)])
    r = gp.Variable(m, "r", type="positive", domain=i)
    t.lo = 1e-3
    t.l = 1
    cones = gp.Equation(m, "cones", domain=i, description="|given| <= r^(1/P) * t^(1 - 1/P)")
    cones[i] = r[i] * gp.math.power(t, P - 1) >= gp.math.power(gp.math.abs(given[i]), P)
    total = gp.Equation(m, "total")
    total[...] = gp.Sum(i, r[i]) == t
    optimum("p_norm", [cones, total], "min", t)

    k = gp.Set(m, "k", records=[f"k{n}" for n in range(1, 5)])
    y = gp.Variable(m, "y", type="positive", domain=k)
    y.lo[k] = 1e-6
    y.l[k] = gp.Ord(k) / 10
    one = gp.Equation(m, "one")
    one[...] = gp.Sum(k, y[k]) == 1
    mean = gp.math.exp(gp.Sum(k, gp.math.log(y[k])) / gp.Card(k))
    optimum("geometric_mean", [one], "max", mean)
    return {"objective": results["power"], **results, "geometric_mean_x": y.toDense().tolist()}


if __name__ == "__main__":
    print(solve())
