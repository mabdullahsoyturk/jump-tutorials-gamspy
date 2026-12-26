"""Economic dispatch of two generators and wind power (first part of power_systems.ipynb).

The model is solved for a range of fuel costs and of demands. Costs and demand are parameters that are changed between
the solves; the frozen model avoids generating the model again, like the in-place variant of the notebook. The largest
demand (2250 MW) exceeds the total capacity of 2200 MW. Upstream does not check the status and tabulates the numbers of
the infeasible solve; here the entry is None.
"""

import gamspy as gp

G_MAX, G_MIN, FUEL_COST = [1000, 1000], [0, 300], [50, 100]
WIND_COST, DEMAND, WIND_FORECAST = 50, 1500, 200


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=["1", "2"], description="generators")
    cost = gp.Parameter(m, "cost", domain=i, records=list(zip("12", FUEL_COST)))
    wind_cost = gp.Parameter(m, "wind_cost", records=WIND_COST)
    demand = gp.Parameter(m, "demand", records=DEMAND)
    g = gp.Variable(m, "g", type="positive", domain=i, description="power output (MW)")
    g.lo[i] = gp.Parameter(m, "g_min", domain=i, records=list(zip("12", G_MIN)))[i]
    g.up[i] = gp.Parameter(m, "g_max", domain=i, records=list(zip("12", G_MAX)))[i]
    w = gp.Variable(m, "w", type="positive", description="wind power (MW)")
    w.up = WIND_FORECAST
    balance = gp.Equation(m, "balance")
    balance[...] = gp.Sum(i, g[i]) + w == demand
    dispatch = gp.Model(
        m,
        "dispatch",
        equations=[balance],
        problem="LP",
        sense="min",
        objective=gp.Sum(i, cost[i] * g[i]) + wind_cost * w,
    )

    def run():
        dispatch.solve()
        if dispatch.status != gp.ModelStatus.OptimalGlobal:
            return {"g1": None, "g2": None, "wind": None, "cost": None}
        output = g.toDict()
        return {"g1": output["1"], "g2": output["2"], "wind": float(w.toValue()), "cost": dispatch.objective_value}

    base = run()
    cost_scale = []
    for k in range(5, 31):
        cost["1"] = FUEL_COST[0] * k / 10
        cost_scale.append(run())
    cost["1"] = FUEL_COST[0]
    demand_scale = []
    for k in range(2, 16):
        demand[...] = DEMAND * k / 10
        demand_scale.append(run())
    demand[...] = DEMAND

    # Expensive wind and 251 values of the fuel cost, with the frozen model.
    wind_cost[...] = 2 * WIND_COST
    dispatch.freeze(modifiables=[cost])
    in_place = []
    for k in range(50, 301):
        cost["1"] = FUEL_COST[0] * k / 100
        dispatch.solve()
        in_place.append(dispatch.objective_value)
    dispatch.unfreeze()
    return {
        "objective": base["cost"],
        "cost_scale": [r["cost"] for r in cost_scale],
        "demand_scale": [r["cost"] for r in demand_scale],
        "demand_scale_wind": [r["wind"] for r in demand_scale],
        "in_place": in_place,
    }


if __name__ == "__main__":
    print(solve())
