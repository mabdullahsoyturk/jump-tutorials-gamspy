"""Clustering of the 20 largest US cities into 3 groups of similar population (geographic_clustering.jl).

The older notebook version of the tutorial uses exact populations, unrounded distances and a tolerance of 2.5
million instead of 3 million; the model is the same.
"""

import math

import gamspy as gp

CITIES = [  # name, population in millions, latitude, longitude
    ("New York, NY", 8.405, 40.7127, -74.0059),
    ("Los Angeles, CA", 3.884, 34.0522, -118.2436),
    ("Chicago, IL", 2.718, 41.8781, -87.6297),
    ("Houston, TX", 2.195, 29.7604, -95.3698),
    ("Philadelphia, PA", 1.553, 39.9525, -75.1652),
    ("Phoenix, AZ", 1.513, 33.4483, -112.0740),
    ("San Antonio, TX", 1.409, 29.4241, -98.4936),
    ("San Diego, CA", 1.355, 32.7157, -117.1610),
    ("Dallas, TX", 1.257, 32.7766, -96.7969),
    ("San Jose, CA", 0.998, 37.3382, -121.8863),
    ("Austin, TX", 0.885, 30.2671, -97.7430),
    ("Indianapolis, IN", 0.843, 39.7684, -86.1580),
    ("Jacksonville, FL", 0.842, 30.3321, -81.6556),
    ("San Francisco, CA", 0.837, 37.7749, -122.4194),
    ("Columbus, OH", 0.822, 39.9611, -82.9987),
    ("Charlotte, NC", 0.792, 35.2270, -80.8431),
    ("Fort Worth, TX", 0.792, 32.7554, -97.3307),
    ("Detroit, MI", 0.688, 42.3314, -83.0457),
    ("El Paso, TX", 0.674, 31.7775, -106.4424),
    ("Memphis, TN", 0.653, 35.1495, -90.0489),
]


def haversine(lat1, lon1, lat2, lon2, radius=6372.8):
    lat1, lon1, lat2, lon2 = map(math.radians, (lat1, lon1, lat2, lon2))
    inner = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return round(2 * radius * math.asin(math.sqrt(inner)))


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=[c[0] for c in CITIES], description="cities")
    j = gp.Alias(m, "j", i)
    k = gp.Set(m, "k", records=["group1", "group2", "group3"])
    population = gp.Parameter(m, "population", domain=i, records=[c[:2] for c in CITIES])
    distance = gp.Parameter(
        m,
        "distance",
        domain=[i, j],
        records=[(a[0], b[0], haversine(*a[2:], *b[2:])) for n, a in enumerate(CITIES) for b in CITIES[:n]],
        description="distance in km, lower triangle",
    )
    pair = gp.Set(m, "pair", domain=[i, j], description="pairs of cities counted once")
    pair[i, j] = gp.Ord(j) < gp.Ord(i)

    x = gp.Variable(m, "x", type="binary", domain=[i, k], description="1 if city i is in group k")
    z = gp.Variable(m, "z", type="binary", domain=[i, j], description="1 if both cities are in the same group")
    deviation = gp.Variable(m, "deviation", domain=k, description="deviation from the mean group population")
    deviation.lo[k] = -3
    deviation.up[k] = 3
    x.fx["New York, NY", "group1"] = 1  # breaks the symmetry between the groups

    one_group = gp.Equation(m, "one_group", domain=i)
    one_group[i] = gp.Sum(k, x[i, k]) == 1
    group_population = gp.Equation(m, "group_population", domain=k)
    group_population[k] = deviation[k] == gp.Sum(i, population[i] * x[i, k]) - gp.Sum(i, population[i]) / gp.Card(k)
    same_group = gp.Equation(m, "same_group", domain=[i, j, k])
    same_group[pair[i, j], k] = z[i, j] >= x[i, k] + x[j, k] - 1

    model = gp.Model(
        m,
        "clustering",
        equations=[one_group, group_population, same_group],
        problem="MIP",
        sense="min",
        objective=gp.Sum(pair, distance[pair] * z[pair]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    group = {city: g for (city, g), value in x.toDict().items() if value > 0.5}
    clusters = sorted(sorted(c for c in group if group[c] == g) for g in set(group.values()))
    return {"objective": model.objective_value, "clusters": clusters}


if __name__ == "__main__":
    print(solve())
