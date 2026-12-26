"""Small model with index-dependent bounds (first example of transitioning_from_matlab.jl)."""

import gamspy as gp


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, 4))
    x = gp.Variable(m, "x", domain=i)
    x.lo[i] = -1
    x.up[i] = gp.Ord(i)
    model = gp.Model(m, "small", equations=[], problem="LP", sense="min", objective=gp.Sum(i, gp.Ord(i) * x[i]))
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "x": x.toDense().tolist()}


if __name__ == "__main__":
    print(solve())
