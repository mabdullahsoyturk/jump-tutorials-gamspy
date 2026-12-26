"""Logistic regression with l2 and l1 regularization (logistic_regression.jl).

Upstream writes the softplus function with two exponential cones per sample. Here log(1 + exp(u)) is used directly, and
the norms are written with a quadratic and with linear constraints.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).parents[2] / "data" / "logistic_regression.json"
WEIGHT = 10


def solve():
    data = json.loads(DATA.read_text())
    m = gp.Container()
    i = gp.Set(m, "i", records=[f"i{k}" for k in range(1, len(data["y"]) + 1)], description="samples")
    j = gp.Set(m, "j", records=[f"j{k}" for k in range(1, len(data["x"][0]) + 1)], description="features")
    x = gp.Parameter(
        m,
        "x",
        domain=[i, j],
        records=[(f"i{a}", f"j{b}", v) for a, row in enumerate(data["x"], 1) for b, v in enumerate(row, 1)],
    )
    y = gp.Parameter(m, "y", domain=i, records=[(f"i{a}", v) for a, v in enumerate(data["y"], 1)], description="labels")

    theta = gp.Variable(m, "theta", domain=j)
    reg = gp.Variable(m, "reg", type="positive", description="norm of theta")
    size = gp.Variable(m, "size", type="positive", domain=j, description="absolute value of theta")
    loss = gp.Sum(i, gp.math.log(1 + gp.math.exp(-y[i] * gp.Sum(j, x[i, j] * theta[j]))))

    l2_norm = gp.Equation(m, "l2_norm")
    l2_norm[...] = gp.Sum(j, gp.math.sqr(theta[j])) <= gp.math.sqr(reg)
    upper = gp.Equation(m, "upper", domain=j)
    upper[j] = theta[j] <= size[j]
    lower = gp.Equation(m, "lower", domain=j)
    lower[j] = -theta[j] <= size[j]
    l1_norm = gp.Equation(m, "l1_norm")
    l1_norm[...] = gp.Sum(j, size[j]) <= reg

    results = {}
    reg.l = 1  # away from the tip of the cone
    for name, equations in {"l2": [l2_norm], "l1": [upper, lower, l1_norm]}.items():
        model = gp.Model(
            m, f"logit_{name}", equations=equations, problem="NLP", sense="min", objective=loss + WEIGHT * reg
        )
        model.solve(solver="conopt")
        assert model.status == gp.ModelStatus.OptimalLocal  # the problem is convex, so this is the optimum
        results[name] = model.objective_value
        results[f"{name}_theta"] = theta.toDense().tolist()
    results["l1_nonzero"] = sum(abs(v) >= 1e-6 for v in results["l1_theta"])
    return {"objective": results["l2"], **results}


if __name__ == "__main__":
    print(solve())
