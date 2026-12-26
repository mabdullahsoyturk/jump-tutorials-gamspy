"""Shortest path as a binary network flow problem (first model of network_flows.jl)."""

import gamspy as gp

ARCS = [("1", "2", 100), ("1", "3", 30), ("2", "3", 20), ("3", "4", 10), ("3", "5", 60), ("4", "2", 15), ("4", "5", 50)]


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, 6), description="nodes")
    j = gp.Alias(m, "j", i)
    cost = gp.Parameter(m, "cost", domain=[i, j], records=ARCS)
    arc = gp.Set(m, "arc", domain=[i, j])
    arc[i, j] = cost[i, j] > 0
    supply = gp.Parameter(m, "supply", domain=i, records=[("1", 1), ("2", -1)], description="1 at start, -1 at end")
    x = gp.Variable(m, "x", type="binary", domain=[i, j], description="1 if the arc is on the path")
    balance = gp.Equation(m, "balance", domain=i)
    balance[i] = gp.Sum(arc[i, j], x[i, j]) - gp.Sum(arc[j, i], x[j, i]) == supply[i]
    model = gp.Model(
        m, "shortest_path", equations=[balance], problem="MIP", sense="min", objective=gp.Sum(arc, cost[arc] * x[arc])
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "arcs": sorted(k for k, v in x.toDict().items() if v > 0.5)}


if __name__ == "__main__":
    print(solve())
