"""Maximum flow from a source to a sink (third model of network_flows.jl)."""

import gamspy as gp

CAPACITY = [
    ("1", "2", 3),
    ("1", "3", 2),
    ("1", "4", 2),
    ("2", "5", 5),
    ("2", "6", 1),
    ("3", "5", 1),
    ("3", "6", 3),
    ("3", "7", 1),
    ("4", "6", 1),
    ("5", "8", 4),
    ("6", "8", 2),
    ("7", "8", 4),
]


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, 9), description="nodes, 1 is the source and 8 the sink")
    j = gp.Alias(m, "j", i)
    capacity = gp.Parameter(m, "capacity", domain=[i, j], records=CAPACITY)
    f = gp.Variable(m, "f", type="positive", domain=[i, j], description="flow")
    f.up[i, j] = capacity[i, j]
    conservation = gp.Equation(m, "conservation", domain=i)
    conservation[i].where[(gp.Ord(i) > 1) & (gp.Ord(i) < gp.Card(i))] = gp.Sum(j, f[i, j]) == gp.Sum(j, f[j, i])
    model = gp.Model(m, "max_flow", equations=[conservation], problem="LP", sense="max", objective=gp.Sum(j, f["1", j]))
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "flow": {k: v for k, v in f.toDict().items() if v > 0}}


if __name__ == "__main__":
    print(solve())
