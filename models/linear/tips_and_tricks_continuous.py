"""Linear reformulations of absolute value, norms, maximum and minimum (first part of tips_and_tricks.jl).

Upstream only states the constraints. Small data and an objective are added here so that every reformulation can be
solved and compared with a closed form.
"""

import gamspy as gp


def absolute_value(value):
    """The smallest t with t >= |x| for a fixed x, modelled in three ways."""
    m = gp.Container()
    x = gp.Variable(m, "x")
    x.fx = value
    t = gp.Variable(m, "t")
    results = []

    # Option 1: two inequalities.
    above = gp.Equation(m, "above")
    above[...] = t >= x
    below = gp.Equation(m, "below")
    below[...] = t >= -x
    option_1 = gp.Model(m, "option_1", equations=[above, below], problem="LP", sense="min", objective=t)

    # Option 2: difference and sum of two nonnegative variables.
    p = gp.Set(m, "p", records=["plus", "minus"])
    z = gp.Variable(m, "z", type="positive", domain=p)
    split = gp.Equation(m, "split")
    split[...] = x == z["plus"] - z["minus"]
    option_2 = gp.Model(m, "option_2", equations=[split], problem="LP", sense="min", objective=gp.Sum(p, z[p]))

    # Option 3: let GAMSPy choose the reformulation, which stays exact when |x| is maximized.
    magnitude, equations = gp.formulations.absolute(x)
    option_3 = gp.Model(m, "option_3", equations=equations, problem="MIP", sense="min", objective=magnitude)

    for model in (option_1, option_2, option_3):
        model.solve()
        assert model.status == gp.ModelStatus.OptimalGlobal
        results.append(model.objective_value)
    return results


def smallest_norm():
    """Minimize the 1-norm and the infinity-norm of x subject to x1 + 2 x2 + 3 x3 = 6."""
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, 4))
    x = gp.Variable(m, "x", domain=i)
    t = gp.Variable(m, "t", domain=i, description="bound on |x[i]|")
    r = gp.Variable(m, "r", description="bound on the largest |x[i]|")
    plane = gp.Equation(m, "plane")
    plane[...] = gp.Sum(i, i.val * x[i]) == 6
    above = gp.Equation(m, "above", domain=i)
    above[i] = t[i] >= x[i]
    below = gp.Equation(m, "below", domain=i)
    below[i] = t[i] >= -x[i]
    largest = gp.Equation(m, "largest", domain=i)
    largest[i] = r >= t[i]
    one = gp.Model(m, "one", equations=[plane, above, below], problem="LP", sense="min", objective=gp.Sum(i, t[i]))
    infinity = gp.Model(m, "infinity", equations=[plane, above, below, largest], problem="LP", sense="min", objective=r)
    for model in (one, infinity):
        model.solve()
        assert model.status == gp.ModelStatus.OptimalGlobal
    return one.objective_value, infinity.objective_value


def maximum_and_minimum(x_value, y_value):
    """The smallest t >= max(x, y) and the largest t <= min(x, y)."""
    m = gp.Container()
    k = gp.Set(m, "k", records=["x", "y"])
    v = gp.Parameter(m, "v", domain=k, records=[("x", x_value), ("y", y_value)])
    t = gp.Variable(m, "t")
    over = gp.Equation(m, "over", domain=k)
    over[k] = t >= v[k]
    under = gp.Equation(m, "under", domain=k)
    under[k] = t <= v[k]
    maximum = gp.Model(m, "maximum", equations=[over], problem="LP", sense="min", objective=t)
    minimum = gp.Model(m, "minimum", equations=[under], problem="LP", sense="max", objective=t)
    for model in (maximum, minimum):
        model.solve()
        assert model.status == gp.ModelStatus.OptimalGlobal
    return maximum.objective_value, minimum.objective_value


def solve():
    one, infinity = smallest_norm()
    largest, smallest = maximum_and_minimum(2, 5)
    return {
        "absolute_value": absolute_value(-3),
        "one_norm": one,
        "infinity_norm": infinity,
        "maximum": largest,
        "minimum": smallest,
    }


if __name__ == "__main__":
    print(solve())
