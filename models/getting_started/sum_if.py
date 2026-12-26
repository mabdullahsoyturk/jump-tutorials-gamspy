"""Flow balance of a sparse graph with a filtered sum (sum_if.jl).

Upstream compares a sum with an `if` over all edges with a sum over precomputed neighbours; both build the same
constraints. In GAMSPy the sum over a sparse set of edges is the fast form. Upstream has no objective; the number of
used edges is minimized here, so that the result is a shortest path with a unique length.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).parents[2] / "data" / "sum_if.json"


def flow_model(edges):
    m = gp.Container()
    size = max(max(edge) for edge in edges)
    n = gp.Set(m, "n", records=range(1, size + 1), description="nodes")
    n1 = gp.Alias(m, "n1", n)
    e = gp.Set(m, "e", domain=[n, n1], records=[tuple(edge) for edge in edges], description="edges")
    demand = gp.Parameter(m, "demand", domain=n, records=[(1, -1), (size, 1)])
    flows = gp.Variable(m, "flows", type="positive", domain=[n, n1])
    balance = gp.Equation(m, "balance", domain=n)
    balance[n] = gp.Sum(e[n1, n], flows[n1, n]) - gp.Sum(e[n, n1], flows[n, n1]) == demand[n]
    model = gp.Model(
        m, "flow", equations=[balance], problem="LP", sense="min", objective=gp.Sum(e[n, n1], flows[n, n1])
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    # The model statistics count the objective variable and the objective equation as well.
    return model.objective_value, int(model.num_equations) - 1


def solve():
    graphs = json.loads(DATA.read_text())
    small, small_rows = flow_model(graphs["small"])
    large, large_rows = flow_model(graphs["large"])
    return {
        "objective": large,
        "small_objective": small,
        "small_constraints": small_rows,
        "large_constraints": large_rows,
    }


if __name__ == "__main__":
    print(solve())
