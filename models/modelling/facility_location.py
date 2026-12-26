"""Uncapacitated and capacitated facility location (facility_location.ipynb)."""

import json
from math import hypot
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).parents[2] / "data" / "facility_location.json"
OPENING_COST = 1


def solve():
    data = json.loads(DATA.read_text())
    clients, facilities = list(zip(*data["clients"])), list(zip(*data["facilities"]))
    m = gp.Container()
    i = gp.Set(m, "i", records=[f"c{k}" for k in range(1, len(clients) + 1)], description="clients")
    j = gp.Set(m, "j", records=[f"f{k}" for k in range(1, len(facilities) + 1)], description="facilities")
    distance = gp.Parameter(
        m,
        "distance",
        domain=[i, j],
        records=[
            (f"c{p}", f"f{q}", hypot(a[0] - b[0], a[1] - b[1]))
            for p, a in enumerate(clients, 1)
            for q, b in enumerate(facilities, 1)
        ],
    )
    demand = gp.Parameter(m, "demand", domain=i, records=[(f"c{k}", v) for k, v in enumerate(data["demand"], 1)])
    capacity = gp.Parameter(m, "capacity", domain=j, records=[(f"f{k}", v) for k, v in enumerate(data["capacity"], 1)])

    x = gp.Variable(m, "x", type="binary", domain=[i, j], description="client is served by the facility")
    y = gp.Variable(m, "y", type="binary", domain=j, description="facility is open")
    service = gp.Equation(m, "service", domain=i)
    service[i] = gp.Sum(j, x[i, j]) == 1
    is_open = gp.Equation(m, "is_open", domain=[i, j])
    is_open[i, j] = x[i, j] <= y[j]
    capacity_limit = gp.Equation(m, "capacity_limit", domain=j)
    capacity_limit[j] = gp.Sum(i, demand[i] * x[i, j]) <= capacity[j] * y[j]

    cost = gp.Sum(j, OPENING_COST * y[j]) + gp.Sum([i, j], distance[i, j] * x[i, j])
    results = {}
    for name, link in {"uncapacitated": is_open, "capacitated": capacity_limit}.items():
        model = gp.Model(m, name, equations=[service, link], problem="MIP", sense="min", objective=cost)
        model.solve(options=gp.Options(relative_optimality_gap=0))
        assert model.status == gp.ModelStatus.OptimalGlobal
        results[name] = model.objective_value
    return {"objective": results["capacitated"], **results}


if __name__ == "__main__":
    print(solve())
