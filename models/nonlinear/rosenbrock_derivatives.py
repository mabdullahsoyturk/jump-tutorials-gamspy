"""Rosenbrock function with exact first and second derivatives (operator_ad.jl and user_defined_hessians.jl).

Upstream registers the function together with hand-written, ForwardDiff or Enzyme derivatives. GAMS differentiates the
model itself; the derivatives at a given point are read from the Jacobian and Hessian that the convert tool writes.
"""

import json
import tempfile
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).parents[2] / "data" / "operator_ad.json"


def solve():
    start = json.loads(DATA.read_text())["x"]
    m = gp.Container()
    x1 = gp.Variable(m, "x1")
    x2 = gp.Variable(m, "x2")
    f = gp.Variable(m, "f")
    define = gp.Equation(m, "define")
    define[...] = f == gp.math.sqr(1 - x1) + 100 * gp.math.sqr(x2 - gp.math.sqr(x1))
    model = gp.Model(m, "rosenbrock", equations=[define], problem="NLP", sense="min", objective=f)

    x1.l, x2.l = start
    with tempfile.TemporaryDirectory() as folder:
        model.convert(folder, gp.FileFormat.GDXJacobian, options=gp.ConvertOptions(GDXHessian=True))
        written = gp.Container(load_from=str(Path(folder) / "jacobian.gdx"))
        jacobian = {tuple(r[:-1]): r[-1] for r in written["A"].records.itertuples(index=False)}
        hessian = {tuple(r[:-1]): r[-1] for r in written["H"].records.itertuples(index=False)}
        names = dict(written["j"].records.itertuples(index=False, name=None))
    # Convert renames the columns to x1, x2, ... and keeps the original names as explanatory text. The row reads
    # f - rosenbrock(x) = 0 up to its sign, which the coefficient of f gives.
    label = {text: column for column, text in names.items()}
    row = next(iter(jacobian))[0]
    scale = -jacobian[row, label["f"]]
    a, b = label["x1"], label["x2"]
    off_diagonal = hessian.get((row, a, b), hessian.get((row, b, a), 0)) * scale
    result = {
        "gradient": [jacobian[row, a] * scale, jacobian[row, b] * scale],
        "hessian": [[hessian[row, a, a] * scale, off_diagonal], [off_diagonal, hessian[row, b, b] * scale]],
    }

    model.solve(solver="conopt")
    assert model.status == gp.ModelStatus.OptimalLocal
    return {"objective": model.objective_value, "x": [float(x1.toValue()), float(x2.toValue())], **result}


if __name__ == "__main__":
    print(solve())
