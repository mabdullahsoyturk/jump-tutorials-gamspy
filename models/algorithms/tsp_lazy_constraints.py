"""Traveling salesperson problem with subtour elimination added on demand (tsp_lazy_constraints.jl).

Upstream shows two variants: solve again after each new constraint, and a solver callback that adds the constraint
lazily. Both give the same tour. GAMSPy has no solver callbacks, so only the first variant is used. To need fewer
integer solves, every subtour of a solution is excluded, not only the shortest one, and the LP relaxation is solved
first, where the disconnected parts of the graph with x > 0 are excluded in the same way.
"""

import json
import math
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).parents[2] / "data" / "tsp_lazy_constraints.json"
MAX_CUTS = 400


def connected_parts(edges):
    """Cities of every connected part of the graph; for an integer solution these are the subtours in visiting order."""
    neighbours = {}
    for a, b in edges:
        neighbours.setdefault(a, []).append(b)
        neighbours.setdefault(b, []).append(a)
    parts, unvisited = [], set(neighbours)
    while unvisited:
        part, stack = [], [min(unvisited)]
        while stack:
            city = stack.pop()
            if city in unvisited:
                unvisited.discard(city)
                part.append(city)
                stack.extend(neighbours[city])
        parts.append(part)
    return parts


def solve():
    points = json.loads(DATA.read_text())
    x_pos, y_pos = points["x"], points["y"]
    n = len(x_pos)
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, n + 1), description="cities")
    j = gp.Alias(m, "j", i)
    pairs = [(a, b) for a in range(1, n + 1) for b in range(a + 1, n + 1)]
    e = gp.Set(m, "e", domain=[i, j], records=pairs, description="edges with i < j")
    d = gp.Parameter(
        m,
        "d",
        domain=[i, j],
        records=[(a, b, math.hypot(x_pos[a - 1] - x_pos[b - 1], y_pos[a - 1] - y_pos[b - 1])) for a, b in pairs],
        description="distance",
    )
    cut = gp.Set(m, "cut", records=[f"cut{k}" for k in range(MAX_CUTS)])
    member = gp.Set(m, "member", domain=[cut, i], description="cities of the subtour excluded by a cut")

    x = gp.Variable(m, "x", type="binary", domain=[i, j], description="edge is used")
    degree = gp.Equation(m, "degree", domain=i, description="two edges at every city")
    degree[i] = gp.Sum(e[i, j], x[i, j]) + gp.Sum(e[j, i], x[j, i]) == 2
    size = gp.Sum(member[cut, i], 1)
    subtour = gp.Equation(m, "subtour", domain=cut)
    subtour[cut].where[size > 0] = gp.Sum(e[i, j].where[member[cut, i] & member[cut, j]], x[i, j]) <= size - 1
    length = gp.Sum(e[i, j], d[i, j] * x[i, j])

    members, rounds = [], 0
    for problem in ("RMIP", "MIP"):
        tsp = gp.Model(m, "tsp", equations=[degree, subtour], problem=problem, sense="min", objective=length)
        while True:
            tsp.solve(options=gp.Options(relative_optimality_gap=0))
            assert tsp.status == gp.ModelStatus.OptimalGlobal
            rounds += 1
            parts = connected_parts([edge for edge, value in x.toDict().items() if value > 1e-6])
            if len(parts) == 1:
                break
            first = len({c for c, _ in members})
            members += [(f"cut{first + k}", city) for k, part in enumerate(parts) for city in part]
            member.setRecords(members)
    return {"objective": tsp.objective_value, "tour": [int(c) for c in parts[0]], "rounds": rounds}


if __name__ == "__main__":
    print(solve())
