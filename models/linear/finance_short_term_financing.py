"""Short-term financing with a credit line, commercial paper and excess funds (first model of finance.jl)."""

import gamspy as gp

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]
NET_CASH_FLOW = [-150, -100, 200, -200, 50, 300]


def solve():
    m = gp.Container()
    t = gp.Set(m, "t", records=MONTHS, description="months")
    issue = gp.Set(m, "issue", domain=t, records=MONTHS[:3], description="months in which paper can be issued")
    flow = gp.Parameter(m, "flow", domain=t, records=list(zip(MONTHS, NET_CASH_FLOW)), description="net cash flow")

    u = gp.Variable(m, "u", type="positive", domain=t, description="drawn from the line of credit")
    v = gp.Variable(m, "v", type="positive", domain=t, description="commercial paper issued")
    w = gp.Variable(m, "w", type="positive", domain=t, description="excess funds")
    wealth = gp.Variable(m, "wealth", description="money at the end of June")
    u.up[t] = 100
    u.fx["Jun"] = 0
    w.fx["Jun"] = 0
    v.fx[t].where[~issue[t]] = 0

    balance = gp.Equation(m, "balance", domain=t, description="cash inflow equals cash outflow")
    balance[t] = (
        u[t] + v[t] - w[t] - 1.01 * u[t.lag(1)] + 1.003 * w[t.lag(1)] - 1.02 * v[t.lag(3)]
        == wealth.where[gp.Ord(t) == gp.Card(t)] - flow[t]
    )
    model = gp.Model(m, "financing", equations=[balance], problem="LP", sense="max", objective=wealth)
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "u": u.toDict(), "v": v.toDict(), "w": w.toDict()}


if __name__ == "__main__":
    print(solve())
