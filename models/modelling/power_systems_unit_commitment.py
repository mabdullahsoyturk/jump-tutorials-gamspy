"""Unit commitment of two generators for a range of demands (second part of power_systems.ipynb).

The text of the notebook multiplies the output limits by the on/off variable u, but its code leaves u out, so the
code is the economic dispatch again. Both versions are solved here: "as_coded" and "linked".
"""

import gamspy as gp

G_MAX, G_MIN, FUEL_COST = [1000, 1000], [0, 300], [50, 100]
WIND_COST, DEMAND, WIND_FORECAST = 50, 1500, 200


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=["1", "2"], description="generators")

    def vector(name, values):
        return gp.Parameter(m, name, domain=i, records=list(zip("12", values)))

    g_max, g_min, cost = vector("g_max", G_MAX), vector("g_min", G_MIN), vector("cost", FUEL_COST)
    demand = gp.Parameter(m, "demand", records=DEMAND)
    g = gp.Variable(m, "g", type="positive", domain=i, description="power output (MW)")
    u = gp.Variable(m, "u", type="binary", domain=i, description="generator is on")
    w = gp.Variable(m, "w", type="positive", description="wind power (MW)")
    w.up = WIND_FORECAST
    balance = gp.Equation(m, "balance")
    balance[...] = gp.Sum(i, g[i]) + w == demand
    total_cost = gp.Sum(i, cost[i] * g[i]) + WIND_COST * w
    limits = {}
    for name, status in {"as_coded": 1, "linked": u[i]}.items():
        upper = gp.Equation(m, f"upper_{name}", domain=i)
        upper[i] = g[i] <= g_max[i] * status
        lower = gp.Equation(m, f"lower_{name}", domain=i)
        lower[i] = g[i] >= g_min[i] * status
        limits[name] = [upper, lower]

    results = {}
    for name, equations in limits.items():
        commitment = gp.Model(
            m, name, equations=[balance, *equations], problem="MIP", sense="min", objective=total_cost
        )
        costs = []
        for k in range(2, 16):
            demand[...] = DEMAND * k / 10
            commitment.solve(options=gp.Options(relative_optimality_gap=0))
            feasible = commitment.status == gp.ModelStatus.OptimalGlobal
            costs.append(commitment.objective_value if feasible else None)
        results[name] = costs
    return {"objective": results["as_coded"][8], **results}


if __name__ == "__main__":
    print(solve())
