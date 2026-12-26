"""Vertex cover, dominating set, matching and colouring (problems_on_graphs.ipynb).

Upstream's dominating set asks every vertex, also a chosen one, for a chosen neighbour (a total dominating set), and
its matching objective counts every edge twice. Both are kept.
"""

import gamspy as gp

COVER_EDGES = [(1, 2), (2, 3), (2, 4), (3, 5), (3, 6), (4, 5)]
DOMINATING_EDGES = [
    *[(1, 2), (1, 10), (2, 3), (2, 11), (3, 4), (3, 6), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (8, 11)],
    *[(9, 10), (9, 11), (10, 11)],
]
MATCHING_EDGES = [(1, 5), (2, 6), (3, 7), (4, 8), (5, 6), (5, 8), (6, 7), (7, 8)]
COLOURING_EDGES = [
    *[(1, 2), (1, 5), (1, 6), (2, 3), (2, 7), (3, 4), (3, 8), (4, 5), (4, 9), (5, 10)],
    *[(6, 7), (6, 10), (7, 8), (8, 9), (9, 10)],
]


def graph(edges):
    """Container with the vertices i and the symmetric adjacency set."""
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, max(max(e) for e in edges) + 1), description="vertices")
    j = gp.Alias(m, "j", i)
    adjacent = gp.Set(m, "adjacent", domain=[i, j], records=[*edges, *[(b, a) for a, b in edges]])
    return m, i, j, adjacent


def optimum(m, name, equations, sense, objective):
    model = gp.Model(m, name, equations=equations, problem="MIP", sense=sense, objective=objective)
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value


def vertex_cover():
    m, i, j, adjacent = graph(COVER_EDGES)
    y = gp.Variable(m, "y", type="binary", domain=i)
    cover = gp.Equation(m, "cover", domain=[i, j])
    cover[adjacent[i, j]] = y[i] + y[j] >= 1
    return optimum(m, "vertex_cover", [cover], "min", gp.Sum(i, y[i]))


def dominating_set():
    m, i, j, adjacent = graph(DOMINATING_EDGES)
    x = gp.Variable(m, "x", type="binary", domain=i)
    dominated = gp.Equation(m, "dominated", domain=i)
    dominated[i] = gp.Sum(adjacent[i, j], x[j]) >= 1
    return optimum(m, "dominating_set", [dominated], "min", gp.Sum(i, x[i]))


def matching():
    m, i, j, adjacent = graph(MATCHING_EDGES)
    x = gp.Variable(m, "x", type="binary", domain=[i, j])
    once = gp.Equation(m, "once", domain=i)
    once[i] = gp.Sum(adjacent[i, j], x[i, j]) <= 1
    symmetric = gp.Equation(m, "symmetric", domain=[i, j])
    symmetric[adjacent[i, j]] = x[i, j] == x[j, i]
    return optimum(m, "matching", [once, symmetric], "max", gp.Sum(adjacent[i, j], x[i, j]))


def colouring():
    m, i, j, adjacent = graph(COLOURING_EDGES)
    k = gp.Alias(m, "k", i)  # one possible colour per vertex
    used = gp.Variable(m, "used", type="binary", domain=k)
    colour = gp.Variable(m, "colour", type="binary", domain=[i, k])
    one = gp.Equation(m, "one", domain=i)
    one[i] = gp.Sum(k, colour[i, k]) == 1
    different = gp.Equation(m, "different", domain=[i, j, k])
    different[adjacent[i, j], k] = colour[i, k] + colour[j, k] <= 1
    link = gp.Equation(m, "link", domain=[i, k])
    link[i, k] = colour[i, k] <= used[k]
    return optimum(m, "colouring", [one, different, link], "min", gp.Sum(k, used[k]))


def solve():
    cover = vertex_cover()
    return {
        "objective": cover,
        "vertex_cover": cover,
        "dominating_set": dominating_set(),
        "matching": matching(),
        "k_colouring": colouring(),
    }


if __name__ == "__main__":
    print(solve())
