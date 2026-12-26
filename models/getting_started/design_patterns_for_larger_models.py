"""One knapsack function with exchangeable variable types (design_patterns_for_larger_models.jl)."""

from dataclasses import dataclass

import gamspy as gp


@dataclass(frozen=True)
class KnapsackData:
    profit: dict[str, float]
    weight: dict[str, float]
    capacity: float

    def __post_init__(self):
        if self.profit.keys() != self.weight.keys():
            raise ValueError("profit and weight need the same objects")
        if min(self.weight.values()) < 0:
            raise ValueError("weight of an object cannot be negative")


DATA = KnapsackData(
    profit={"apple": 5, "banana": 3, "cherry": 2, "date": 7, "eggplant": 4},
    weight={"apple": 2, "banana": 8, "cherry": 4, "date": 2, "eggplant": 5},
    capacity=10,
)


def solve_knapsack(data, integer=False, limit=None):
    """Return (objective, amounts), or None when the problem is infeasible."""
    m = gp.Container()
    i = gp.Set(m, "i", records=list(data.profit), description="objects")
    profit = gp.Parameter(m, "profit", domain=i, records=list(data.profit.items()))
    weight = gp.Parameter(m, "weight", domain=i, records=list(data.weight.items()))
    x = gp.Variable(m, "x", type="integer" if integer else "binary", domain=i)
    if limit is not None:
        x.up[i] = limit
    capacity = gp.Equation(m, "capacity")
    capacity[...] = gp.Sum(i, weight[i] * x[i]) <= data.capacity
    knapsack = gp.Model(
        m, "knapsack", equations=[capacity], problem="MIP", sense="max", objective=gp.Sum(i, profit[i] * x[i])
    )
    knapsack.solve(options=gp.Options(relative_optimality_gap=0))
    if knapsack.status != gp.ModelStatus.OptimalGlobal:
        assert knapsack.status in (gp.ModelStatus.IntegerInfeasible, gp.ModelStatus.InfeasibleNoSolution)
        return None
    return knapsack.objective_value, {k: round(v) for k, v in x.toDict().items()}


def solve():
    binary = solve_knapsack(DATA)
    return {
        "objective": binary[0],
        "binary": binary[1],
        "integer": solve_knapsack(DATA, integer=True)[0],
        "limit_3": solve_knapsack(DATA, integer=True, limit=3)[0],
        "negative_capacity": solve_knapsack(KnapsackData(DATA.profit, DATA.weight, -10)),
    }


if __name__ == "__main__":
    print(solve())
