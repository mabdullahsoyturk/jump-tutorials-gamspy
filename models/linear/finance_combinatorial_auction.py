"""Combinatorial auction that selects the winning bids (second model of finance.jl)."""

import gamspy as gp

BIDS = {  # bid: (price, items)
    "b1": (6, ["i1"]),
    "b2": (3, ["i2"]),
    "b3": (12, ["i3", "i4"]),
    "b4": (12, ["i1", "i3"]),
    "b5": (8, ["i2", "i4"]),
    "b6": (16, ["i1", "i3", "i4"]),
}


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=["i1", "i2", "i3", "i4"], description="items")
    j = gp.Set(m, "j", records=list(BIDS), description="bids")
    contains = gp.Set(m, "contains", domain=[j, i], records=[(b, k) for b, (_, items) in BIDS.items() for k in items])
    price = gp.Parameter(m, "price", domain=j, records=[(b, p) for b, (p, _) in BIDS.items()])
    y = gp.Variable(m, "y", type="binary", domain=j, description="1 if the bid wins")
    sell_once = gp.Equation(m, "sell_once", domain=i, description="each item is sold at most once")
    sell_once[i] = gp.Sum(contains[j, i], y[j]) <= 1
    model = gp.Model(
        m, "auction", equations=[sell_once], problem="MIP", sense="max", objective=gp.Sum(j, price[j] * y[j])
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "winners": [b for b, value in y.toDict().items() if value > 0.5]}


if __name__ == "__main__":
    print(solve())
