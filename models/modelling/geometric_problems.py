"""Projection, distance of polyhedra, linear placement and floor planning (geometric_problems.ipynb).

All four problems are convex, so the local optima of the NLP solver are global.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).parents[2] / "data" / "geometric_problems.json"
FIXED = [(1, 1), (1, -1), (-1, -1), (-1, 1), (1, -0.5), (-1, -0.2), (-0.2, -1), (0.1, 1)]
LINKS = [
    *[(1, 4), (1, 3), (1, 5), (1, 7), (1, 8), (1, 11), (1, 14), (2, 3), (2, 4), (2, 6), (2, 8), (2, 9), (2, 13)],
    *[(3, 4), (3, 8), (3, 11), (4, 5), (4, 9), (4, 10), (4, 12), (4, 12), (5, 6), (5, 7), (5, 10), (5, 14)],
    *[(6, 9), (6, 11)],
]
MIN_AREAS = [[100, 100, 100, 100, 100], [20, 50, 80, 150, 200], [180, 80, 80, 80, 80], [20, 150, 20, 200, 110]]
SPACING = 1


def optimum(m, name, equations, problem, objective):
    model = gp.Model(m, name, equations=equations, problem=problem, sense="min", objective=objective)
    model.solve(solver="conopt")
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)
    return model.objective_value


def projection(point, a_data, b):
    """Squared distance of a point to the hyperplane a'x = b."""
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, len(point) + 1))
    x = gp.Parameter(m, "x", domain=i, records=list(enumerate(point, 1)))
    a = gp.Parameter(m, "a", domain=i, records=list(enumerate(a_data, 1)))
    x0 = gp.Variable(m, "x0", domain=i)
    plane = gp.Equation(m, "plane")
    plane[...] = gp.Sum(i, x0[i] * a[i]) == b
    return optimum(m, "projection", [plane], "QCP", gp.Sum(i, gp.math.sqr(x[i] - x0[i])))


def polyhedra_distance(data):
    """Squared distance of the polyhedra A_1 x <= b_1 and A_2 y <= b_2."""
    m = gp.Container()
    size = len(data["b_1"])
    k = gp.Set(m, "k", records=["1", "2"], description="polyhedra")
    i = gp.Set(m, "i", records=[f"r{p}" for p in range(1, size + 1)])
    j = gp.Set(m, "j", records=[f"c{p}" for p in range(1, size + 1)])
    a = gp.Parameter(
        m,
        "a",
        domain=[k, i, j],
        records=[
            (n, f"r{p}", f"c{q}", v)
            for n in "12"
            for p, row in enumerate(data[f"a_{n}"], 1)
            for q, v in enumerate(row, 1)
        ],
    )
    b = gp.Parameter(
        m, "b", domain=[k, i], records=[(n, f"r{p}", v) for n in "12" for p, v in enumerate(data[f"b_{n}"], 1)]
    )
    x = gp.Variable(m, "x", domain=[k, j])
    inside = gp.Equation(m, "inside", domain=[k, i])
    inside[k, i] = gp.Sum(j, a[k, i, j] * x[k, j]) <= b[k, i]
    return optimum(m, "polyhedra", [inside], "QCP", gp.Sum(j, gp.math.sqr(x["1", j] - x["2", j])))


def linear_placement():
    """Positions of six free points with the smallest sum of squared link lengths."""
    m = gp.Container()
    free = len({p for link in LINKS for p in link}) - len(FIXED)
    i = gp.Set(m, "i", records=range(1, free + len(FIXED) + 1), description="points")
    j = gp.Alias(m, "j", i)
    axis = gp.Set(m, "axis", records=["horizontal", "vertical"])
    count = {link: LINKS.count(link) for link in LINKS}  # upstream lists the link (4, 12) twice
    links = gp.Parameter(m, "links", domain=[i, j], records=[(*link, number) for link, number in count.items()])
    p = gp.Variable(m, "p", domain=[i, axis], description="coordinates")
    for n, (a, b) in enumerate(FIXED, free + 1):
        p.fx[str(n), "horizontal"] = a
        p.fx[str(n), "vertical"] = b
    lengths = gp.Sum([i, j, axis], links[i, j] * gp.math.sqr(p[i, axis] - p[j, axis]))
    return optimum(m, "placement", [], "QCP", lengths)


def floor_planning(areas):
    """Smallest half perimeter of a floor with five rectangles of given relative position and minimum area."""
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, 6), description="rectangles")
    j = gp.Alias(m, "j", i)
    left = gp.Set(m, "left", domain=[i, j], records=[(1, 3), (2, 3), (3, 5), (4, 5)], description="i is left of j")
    below = gp.Set(m, "below", domain=[i, j], records=[(2, 1), (1, 4), (3, 4)], description="i is below j")
    area = gp.Parameter(m, "area", domain=i, records=list(enumerate(areas, 1)))
    x, y, w, h = (gp.Variable(m, name, type="positive", domain=i) for name in ("x", "y", "w", "h"))
    width, height = gp.Variable(m, "width"), gp.Variable(m, "height")
    x.lo[i], y.lo[i] = SPACING, SPACING
    w.l[i], h.l[i] = 10, 10

    horizontal = gp.Equation(m, "horizontal", domain=[i, j])
    horizontal[left[i, j]] = x[i] + w[i] + SPACING <= x[j]
    vertical = gp.Equation(m, "vertical", domain=[i, j])
    vertical[below[i, j]] = y[i] + h[i] + SPACING <= y[j]
    right_end = gp.Equation(m, "right_end")
    right_end[...] = x["5"] + w["5"] + SPACING <= width
    top_end = gp.Equation(m, "top_end", domain=i)
    top_end[i].where[gp.Ord(i) >= 4] = y[i] + h[i] + SPACING <= height
    flat = gp.Equation(m, "flat", domain=i, description="aspect ratio")
    flat[i] = w[i] <= 5 * h[i]
    tall = gp.Equation(m, "tall", domain=i, description="aspect ratio")
    tall[i] = h[i] <= 5 * w[i]
    large = gp.Equation(m, "large", domain=i)
    large[i] = area[i] <= h[i] * w[i]
    return optimum(m, "floor", [horizontal, vertical, right_end, top_end, flat, tall, large], "QCP", width + height)


def solve():
    data = json.loads(DATA.read_text())
    distance = projection(data["point"], data["a"], data["b"])
    return {
        "objective": distance,
        "projection": distance,
        "polyhedra_distance": polyhedra_distance(data),
        "linear_placement": linear_placement(),
        "floor_planning": [floor_planning(areas) for areas in MIN_AREAS],
    }


if __name__ == "__main__":
    print(solve())
