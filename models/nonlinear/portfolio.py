"""Markowitz portfolio with a return target, and the efficient frontier (portfolio.jl, also finance.ipynb)."""

import gamspy as gp
import numpy as np

STOCKS = ["IBM", "WMT", "SEHI"]
PRICES = np.array(
    [
        [93.043, 51.826, 1.063],
        [84.585, 52.823, 0.938],
        [111.453, 56.477, 1.000],
        [99.525, 49.805, 0.938],
        [95.819, 50.287, 1.438],
        [114.708, 51.521, 1.700],
        [111.515, 51.531, 2.540],
        [113.211, 48.664, 2.390],
        [104.942, 55.744, 3.120],
        [99.827, 47.916, 2.980],
        [91.607, 49.438, 1.900],
        [107.937, 51.336, 1.750],
        [115.590, 55.081, 1.800],
    ]
)
BUDGET, TARGET, POINTS = 1000, 50, 50


def solve():
    returns = np.diff(PRICES, axis=0) / PRICES[:-1]
    covariance = np.cov(returns, rowvar=False)
    m = gp.Container()
    i = gp.Set(m, "i", records=STOCKS)
    j = gp.Alias(m, "j", i)
    r = gp.Parameter(m, "r", domain=i, records=returns.mean(axis=0), description="mean return")
    q = gp.Parameter(m, "q", domain=[i, j], records=covariance, description="covariance of the returns")
    x = gp.Variable(m, "x", type="positive", domain=i, description="amount invested")
    variance = gp.Sum([i, j], x[i] * q[i, j] * x[j])
    expected_return = gp.Sum(i, r[i] * x[i])

    budget = gp.Equation(m, "budget")
    budget[...] = gp.Sum(i, x[i]) <= BUDGET
    target = gp.Equation(m, "target")
    target[...] = expected_return >= TARGET
    markowitz = gp.Model(m, "markowitz", equations=[budget, target], problem="QCP", sense="min", objective=variance)
    markowitz.solve(solver="conopt")
    assert markowitz.status == gp.ModelStatus.OptimalLocal  # convex problem
    result = {"objective": markowitz.objective_value, "x": x.toDense().tolist()}

    # Efficient frontier: largest return for equidistant limits on the variance.
    best = returns.mean(axis=0).argmax()
    largest = BUDGET**2 * covariance[best, best]
    limit = gp.Parameter(m, "limit", records=largest)
    risk = gp.Equation(m, "risk")
    risk[...] = variance <= limit
    frontier = gp.Model(m, "frontier", equations=[budget, risk], problem="QCP", sense="max", objective=expected_return)
    points = []
    for k in range(1, POINTS):
        limit[...] = largest * k / (POINTS - 1)
        frontier.solve(solver="conopt")
        assert frontier.status == gp.ModelStatus.OptimalLocal
        points.append(frontier.objective_value)
    return {**result, "frontier_return": points}


if __name__ == "__main__":
    print(solve())
