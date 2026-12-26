"""A-, E- and D-optimal experiment design (experiment_design.jl, also experiment_design.ipynb).

The information matrix M = sum_k (np_k / n) v_k v_k' has to stay positive semidefinite. GAMSPy has no semidefinite
cone, so M (or M - t I) is written as L L' with a lower triangular L and the problems are solved as NLPs.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).parents[2] / "data" / "experiment_design.json"
MAX_RUNS, TOTAL_RUNS = 3, 12


def solve():
    v_data = json.loads(DATA.read_text())["v"]
    m = gp.Container()
    i = gp.Set(m, "i", records=[f"q{a}" for a in range(1, len(v_data) + 1)], description="estimated parameters")
    j, r = gp.Alias(m, "j", i), gp.Alias(m, "r", i)
    k = gp.Set(m, "k", records=[f"p{b}" for b in range(1, len(v_data[0]) + 1)], description="experiments")
    v = gp.Parameter(
        m,
        "v",
        domain=[i, k],
        records=[(f"q{a}", f"p{b}", x) for a, row in enumerate(v_data, 1) for b, x in enumerate(row, 1)],
    )
    np_ = gp.Variable(m, "np", type="positive", domain=k, description="number of runs of each experiment")
    np_.up[k] = MAX_RUNS
    np_.l[k] = TOTAL_RUNS / len(v_data[0])
    low = gp.Variable(m, "low", domain=[i, j], description="lower triangular factor")
    low.fx[i, j].where[gp.Ord(j) > gp.Ord(i)] = 0
    low.lo[i, i] = 0
    low.l[i, i] = 1
    t = gp.Variable(m, "t", description="smallest eigenvalue")
    inv = gp.Variable(m, "inv", domain=[i, j], description="inverse of the factor")
    inv.fx[i, j].where[gp.Ord(j) > gp.Ord(i)] = 0
    inv.l[i, i] = 1

    budget = gp.Equation(m, "budget")
    budget[...] = gp.Sum(k, np_[k]) <= TOTAL_RUNS
    lower_part = gp.Ord(j) <= gp.Ord(i)
    information = gp.Sum(k, np_[k] / TOTAL_RUNS * v[i, k] * v[j, k])
    factor = gp.Equation(m, "factor", domain=[i, j], description="information matrix equals L L'")
    factor[i, j].where[lower_part] = information == gp.Sum(r, low[i, r] * low[j, r])
    shifted = gp.Equation(m, "shifted", domain=[i, j], description="information matrix minus t I equals L L'")
    shifted[i, j].where[lower_part] = information - t.where[gp.Ord(i) == gp.Ord(j)] == gp.Sum(r, low[i, r] * low[j, r])
    inverse = gp.Equation(m, "inverse", domain=[i, j], description="L inv(L) = I")
    inverse[i, j].where[lower_part] = gp.Sum(r, low[i, r] * inv[r, j]) == gp.Number(1).where[gp.Ord(i) == gp.Ord(j)]

    designs = {
        # trace of the inverse of L L' is the squared Frobenius norm of the inverse of L
        "a_optimal": ([budget, factor, inverse], "min", gp.Sum([i, j], gp.math.sqr(inv[i, j]))),
        "e_optimal": ([budget, shifted], "max", t),
        "d_optimal": ([budget, factor], "max", 2 * gp.Sum(i, gp.math.log(low[i, i]))),
    }
    results = {}
    for name, (equations, sense, objective) in designs.items():
        low.lo[i, i] = 0 if name == "e_optimal" else 1e-3
        model = gp.Model(m, name, equations=equations, problem="NLP", sense=sense, objective=objective)
        model.solve(solver="conopt")
        assert model.status == gp.ModelStatus.OptimalLocal
        results[name] = model.objective_value
        results[f"{name}_np"] = np_.toDense().tolist()
    return {"objective": results["a_optimal"], **results}


if __name__ == "__main__":
    print(solve())
