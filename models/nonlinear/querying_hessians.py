"""Jacobian and Hessian of the Lagrangian at the solution of a constrained Rosenbrock problem (querying_hessians.jl).

The derivatives come from the Jacobian and Hessian that the convert tool writes. Upstream adds the duals to the
Hessian with a plus sign. For the duals of JuMP and GAMS the Lagrangian is f(x) - sum_i y_i g_i(x), so the result of
upstream ("hessian_upstream") is not the Hessian of the Lagrangian; "hessian" is.
"""

import tempfile
from pathlib import Path

import gamspy as gp
import numpy as np


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=["1", "2"])
    x = gp.Variable(m, "x", domain=i)
    x.l["1"] = -1
    x.l["2"] = -2
    f = gp.Variable(m, "f")
    g_1 = gp.Equation(m, "g_1")
    g_1[...] = gp.math.sqr(x["1"]) <= 1
    g_2 = gp.Equation(m, "g_2")
    g_2[...] = gp.math.sqr(x["1"] + x["2"]) <= 2
    g_0 = gp.Equation(m, "g_0", description="objective function")
    g_0[...] = gp.math.sqr(1 - x["1"]) + 100 * gp.math.sqr(x["2"] - gp.math.sqr(x["1"])) == f
    model = gp.Model(m, "rosenbrock", equations=[g_0, g_1, g_2], problem="NLP", sense="min", objective=f)
    model.solve(solver="conopt")
    assert model.status == gp.ModelStatus.OptimalLocal
    objective = model.objective_value  # convert resets it

    with tempfile.TemporaryDirectory() as folder:
        model.convert(folder, gp.FileFormat.GDXJacobian, options=gp.ConvertOptions(GDXHessian=True))
        written = gp.Container(load_from=str(Path(folder) / "jacobian.gdx"))
        rows = {name: text for name, text in written["i"].records.itertuples(index=False, name=None)}
        columns = {name: text for name, text in written["j"].records.itertuples(index=False, name=None)}
        position = {"x(1)": 0, "x(2)": 1}
        jacobian = {name: np.zeros(2) for name in rows.values()}
        for row, column, value in written["A"].records.itertuples(index=False, name=None):
            if columns[column] in position:
                jacobian[rows[row]][position[columns[column]]] = value
        hessian = {name: np.zeros((2, 2)) for name in rows.values()}
        for row, c1, c2, value in written["H"].records.itertuples(index=False, name=None):
            p, q = position[columns[c1]], position[columns[c2]]
            hessian[rows[row]][p, q] = hessian[rows[row]][q, p] = value

    duals = [float(g.toDense(column="marginal")) for g in (g_1, g_2)]
    curvature = duals[0] * hessian["g_1"] + duals[1] * hessian["g_2"]
    lagrangian = hessian["g_0"] - curvature
    upstream = hessian["g_0"] + curvature
    return {
        "objective": objective,
        "x": x.toDense().tolist(),
        "duals": duals,
        "jacobian": [jacobian["g_1"].tolist(), jacobian["g_2"].tolist()],
        "hessian": lagrangian.tolist(),
        "hessian_upstream": upstream.tolist(),
        "eigenvalues_upstream": np.linalg.eigvalsh(upstream).tolist(),
    }


if __name__ == "__main__":
    print(solve())
