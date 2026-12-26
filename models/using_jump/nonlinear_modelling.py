"""Maximum likelihood estimate of a normal distribution, for two samples (nonlinear_modelling.ipynb).

The first cells of the notebook declare a nonlinear model that is never solved (its constraint exp(x) + y^4 <= 0 has no
solution). Upstream draws a second sample, but does not pass it to the model, so its second solve repeats the first
one; here the second sample is used.
"""

import json
from math import exp, log, pi
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).parents[2] / "data" / "nonlinear_modelling.json"


def solve():
    data = json.loads(DATA.read_text())
    n = len(data["first"])
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, n + 1), description="observations")
    sample = gp.Parameter(m, "sample", domain=i)
    mean = gp.Variable(m, "mean")
    std = gp.Variable(m, "std", type="positive")
    std.lo = 1e-4
    mean.l, std.l = data["mean"], data["std"]
    log_likelihood = -n / 2 * (log(2 * pi) + 2 * gp.math.log(std)) - gp.Sum(i, gp.math.sqr(sample[i] - mean)) / (
        2 * gp.math.sqr(std)
    )
    mle = gp.Model(m, "mle", equations=[], problem="NLP", sense="max", objective=log_likelihood)
    results = {}
    for name in ("first", "second"):
        sample.setRecords([(k, v) for k, v in enumerate(data[name], 1)])
        mle.solve(solver="conopt")
        assert mle.status == gp.ModelStatus.OptimalLocal
        results[name] = {
            "log_likelihood": mle.objective_value,
            "mean": float(mean.toValue()),
            "variance": float(std.toValue()) ** 2,
        }
    results["first"]["likelihood"] = exp(results["first"]["log_likelihood"])
    return {"objective": results["first"]["log_likelihood"], **results}


if __name__ == "__main__":
    print(solve())
