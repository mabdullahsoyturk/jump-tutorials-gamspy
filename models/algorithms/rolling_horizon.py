"""Battery and thermal generation planned over a rolling horizon (rolling_horizon.jl).

Every window covers 48 hours, of which 24 are kept. The demand and solar series are synthetic, see
oracle/make_rolling_horizon_data.py. The model over the full week is added to show what the rolling plan loses.
"""

import csv
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parent.parent.parent / "data" / "rolling_horizon.csv"
WINDOW = 48
MOVE_FORWARD = 24
SOLAR_INVESTMENT = 150


def build(hours):
    m = gp.Container()
    t = gp.Set(m, "t", records=range(1, hours + 1), description="hours of the window")
    demand = gp.Parameter(m, "demand", domain=t)
    available = gp.Parameter(m, "available", domain=t, description="solar power available")
    initial = gp.Parameter(m, "initial", description="storage level at the start of the window")
    r = gp.Variable(m, "r", type="positive", domain=t, description="solar production")
    p = gp.Variable(m, "p", type="positive", domain=t, description="thermal production")
    s = gp.Variable(m, "s", type="positive", domain=t, description="storage level")
    c = gp.Variable(m, "c", type="positive", domain=t, description="charging")
    d = gp.Variable(m, "d", type="positive", domain=t, description="discharging")
    p.up[t] = 150
    s.up[t] = 40
    c.up[t] = 10
    d.up[t] = 10
    balance = gp.Equation(m, "balance", domain=t)
    balance[t] = p[t] + r[t] + d[t] == demand[t] + c[t]
    storage = gp.Equation(m, "storage", domain=t)
    storage[t] = s[t] == initial.where[gp.Ord(t) == 1] + s[t.lag(1)] + 0.9 * c[t] - d[t] / 0.9
    solar = gp.Equation(m, "solar", domain=t)
    solar[t] = r[t] <= available[t]
    model = gp.Model(
        m, "window", equations=[balance, storage, solar], problem="LP", sense="min", objective=50 * gp.Sum(t, p[t])
    )
    return model, demand, available, initial, p, s


def solve():
    with open(DATA) as f:
        rows = list(csv.DictReader(f))
    demand_mw = [float(row["demand_MW"]) for row in rows]
    solar_mw = [SOLAR_INVESTMENT * float(row["solar_pu"]) for row in rows]
    total = len(rows)

    model, demand, available, initial, p, s = build(WINDOW)
    thermal, level, window_objectives = [], 0.0, []
    for offset in range(0, total - WINDOW + 1, MOVE_FORWARD):
        demand.setRecords([(h + 1, demand_mw[offset + h]) for h in range(WINDOW)])
        available.setRecords([(h + 1, solar_mw[offset + h]) for h in range(WINDOW)])
        initial[...] = level
        model.solve()
        assert model.status == gp.ModelStatus.OptimalGlobal
        window_objectives.append(model.objective_value)
        keep = WINDOW if offset + WINDOW == total else MOVE_FORWARD
        thermal += list(p.toDict().values())[:keep]
        level = s.toDict()[str(keep)]

    full, demand, available, initial, _, _ = build(total)
    demand.setRecords(list(enumerate(demand_mw, start=1)))
    available.setRecords(list(enumerate(solar_mw, start=1)))
    full.solve()
    assert full.status == gp.ModelStatus.OptimalGlobal
    return {
        "objective": 50 * sum(thermal),
        "window_objectives": window_objectives,
        "full_horizon": full.objective_value,
    }


if __name__ == "__main__":
    print(solve())
