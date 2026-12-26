"""Modulo, logic, disjunctions, indicators and special variable types (second part of tips_and_tricks.jl).

Upstream only states the constraints. Small data and an objective are added here so that every reformulation can be
solved and compared with a closed form. This file also covers the notebook integer_programming.ipynb except for its
matrix example.
"""

import gamspy as gp

EXACT = gp.Options(relative_optimality_gap=0)


def optimum(m, name, equations, sense, objective):
    model = gp.Model(m, name, equations=equations, problem="MIP", sense=sense, objective=objective)
    model.solve(options=EXACT)
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value


def modulo(x_value, n):
    """Quotient and remainder of x / n."""
    m = gp.Container()
    x = gp.Variable(m, "x", type="integer")
    x.fx = x_value
    y = gp.Variable(m, "y", type="integer", description="remainder")
    y.up = n - 1
    z = gp.Variable(m, "z", type="integer", description="quotient")
    divide = gp.Equation(m, "divide")
    divide[...] = x == n * z + y
    optimum(m, "modulo", [divide], "min", y)
    return round(z.toValue()), round(y.toValue())


def boolean_operators():
    """Truth tables of or, and, not and implies, one case per combination of the inputs."""
    m = gp.Container()
    cases = [("00", 0, 0), ("01", 0, 1), ("10", 1, 0), ("11", 1, 1)]
    c = gp.Set(m, "c", records=[k for k, _, _ in cases], description="combinations of the inputs")
    a = gp.Variable(m, "a", type="binary", domain=c)
    b = gp.Variable(m, "b", type="binary", domain=c)
    a.fx[c] = gp.Parameter(m, "a_value", domain=c, records=[(k, v) for k, v, _ in cases])[c]
    b.fx[c] = gp.Parameter(m, "b_value", domain=c, records=[(k, v) for k, _, v in cases])[c]
    out = gp.Variable(m, "out", type="binary", domain=c)

    either = [gp.Equation(m, f"or_{n}", domain=c) for n in range(3)]
    either[0][c] = a[c] <= out[c]
    either[1][c] = b[c] <= out[c]
    either[2][c] = out[c] <= a[c] + b[c]
    both = [gp.Equation(m, f"and_{n}", domain=c) for n in range(3)]
    both[0][c] = out[c] <= a[c]
    both[1][c] = out[c] <= b[c]
    both[2][c] = out[c] >= a[c] + b[c] - 1
    negation = gp.Equation(m, "negation", domain=c)
    negation[c] = out[c] == 1 - a[c]
    implication = gp.Equation(m, "implication", domain=c)
    implication[c] = a[c] <= out[c]

    # The first three operators determine the output; the smallest output implied by a is a itself.
    tables = {}
    for name, equations in {"or": either, "and": both, "not": [negation], "implies": [implication]}.items():
        optimum(m, f"table_{name}", equations, "min", gp.Sum(c, out[c]))
        tables[name] = [round(v) for v in out.toDict().values()]
    return tables


def disjunction():
    """Maximize x1 + x2 for x <= 10 when x1 <= 1 or x2 <= 2 has to hold."""
    m = gp.Container()
    i = gp.Set(m, "i", records=["1", "2"])
    limit = gp.Parameter(m, "limit", domain=i, records=[("1", 1), ("2", 2)])
    x = gp.Variable(m, "x", domain=i)
    x.up[i] = 10
    y = gp.Variable(m, "y", type="binary", domain=i)
    one = gp.Equation(m, "one", description="exactly one branch")
    one[...] = gp.Sum(i, y[i]) == 1

    # Trick 1: indicator constraints. Trick 2: a big-M term that relaxes the other constraint.
    _, indicator = gp.formulations.indicator(y[i], 1, x[i] <= limit[i])
    big_m = gp.Equation(m, "big_m", domain=i)
    big_m[i] = x[i] <= limit[i] + 100 * y[i]
    total = gp.Sum(i, x[i])
    return [
        optimum(m, "by_indicator", [one, *indicator], "max", total),
        optimum(m, "by_big_m", [one, big_m], "max", total),
    ]


def indicator_constraints():
    """Maximize x1 + x2 for 0 <= x <= 10 when x1 + x2 <= 1 has to hold for z = 1, or for z = 0."""
    results = {}
    for active in (1, 0):
        m = gp.Container()
        i = gp.Set(m, "i", records=["1", "2"])
        x = gp.Variable(m, "x", type="positive", domain=i)
        x.up[i] = 10
        z = gp.Variable(m, "z", type="binary")
        total = gp.Sum(i, x[i])
        _, native = gp.formulations.indicator(z, active, total <= 1, native=True)
        big_m = gp.Equation(m, "big_m")
        big_m[...] = total <= 1 + 100 * ((1 - z) if active else z)
        for value in (0, 1):
            z.fx = value
            results[f"active_{active}_z_{value}"] = [
                optimum(m, f"native_{value}", native, "max", total),
                optimum(m, f"big_m_{value}", [big_m], "max", total),
            ]
    return results


def semicontinuous():
    """The smallest x >= demand in {0} or [1, 2], as a variable type and with a binary variable."""
    m = gp.Container()
    demand = gp.Parameter(m, "demand")
    s = gp.Variable(m, "s", type="semicont")
    s.lo, s.up = 1, 2
    x = gp.Variable(m, "x")
    z = gp.Variable(m, "z", type="binary")
    cover_s = gp.Equation(m, "cover_s")
    cover_s[...] = s >= demand
    cover_x = gp.Equation(m, "cover_x")
    cover_x[...] = x >= demand
    upper = gp.Equation(m, "upper")
    upper[...] = x <= 2 * z
    lower = gp.Equation(m, "lower")
    lower[...] = x >= 1 * z
    results = []
    for value in (0, 0.5, 1.5):
        demand[...] = value
        results.append(
            [optimum(m, "typed", [cover_s], "min", s), optimum(m, "linear", [cover_x, upper, lower], "min", x)]
        )
    return results


def semi_integer():
    """The smallest x >= demand in {0} or {5, ..., 10}, as a variable type and with a binary variable."""
    m = gp.Container()
    demand = gp.Parameter(m, "demand")
    s = gp.Variable(m, "s", type="semiint")
    s.lo, s.up = 5, 10
    x = gp.Variable(m, "x", type="integer")
    z = gp.Variable(m, "z", type="binary")
    cover_s = gp.Equation(m, "cover_s")
    cover_s[...] = s >= demand
    cover_x = gp.Equation(m, "cover_x")
    cover_x[...] = x >= demand
    upper = gp.Equation(m, "upper")
    upper[...] = x <= 10 * z
    lower = gp.Equation(m, "lower")
    lower[...] = x >= 5 * z
    results = []
    for value in (0, 2, 5.5):
        demand[...] = value
        results.append(
            [optimum(m, "typed", [cover_s], "min", s), optimum(m, "linear", [cover_x, upper, lower], "min", x)]
        )
    return results


def special_ordered_sets():
    """Maximize a weighted sum of three variables in [0, 1] that form an SOS1 or an SOS2 set."""
    m = gp.Container()
    # The order of the SOS2 set is given upstream by the weights [3, 1, 2], which means x2, x3, x1.
    i = gp.Set(m, "i", records=["x2", "x3", "x1"])
    gain = gp.Parameter(m, "gain", domain=i, records=[("x1", 5), ("x2", 4), ("x3", 1)])
    results = []
    for kind in ("sos1", "sos2"):
        x = gp.Variable(m, f"x_{kind}", type=kind, domain=i)
        x.up[i] = 1
        limit = gp.Equation(m, f"limit_{kind}", domain=i)
        limit[i] = x[i] <= 1
        results.append(optimum(m, f"model_{kind}", [limit], "max", gp.Sum(i, gain[i] * x[i])))
    return results


def solve():
    return {
        "modulo": modulo(11, 4),
        "days_and_hours": modulo(50, 24),
        "boolean": boolean_operators(),
        "disjunction": disjunction(),
        "indicator": indicator_constraints(),
        "semicontinuous": semicontinuous(),
        "semi_integer": semi_integer(),
        "special_ordered_sets": special_ordered_sets(),
    }


if __name__ == "__main__":
    print(solve())
