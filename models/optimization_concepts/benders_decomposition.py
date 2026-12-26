"""Benders decomposition of a small MIP (benders_decomposition.ipynb and benders_lazy_constraints.ipynb).

max c1'x + c2'v with A1 x + A2 v <= b, v >= 0 and integer x >= 0. The second notebook adds the same cuts in a
lazy-constraint callback of the solver, which GAMSPy does not offer; the loop below covers both.
"""

import gamspy as gp

C1, C2, B = [-1, -4], [-2, -3], [-2, -3]
A1 = [[1, -3], [-1, -3]]
A2 = [[1, -2], [-1, -1]]
MAX_CUTS = 30
EXACT = gp.Options(relative_optimality_gap=0)


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=["row1", "row2"])
    j = gp.Set(m, "j", records=["col1", "col2"])
    k = gp.Set(m, "k", records=[f"cut{n}" for n in range(1, MAX_CUTS + 1)])

    def vector(name, domain, values):
        return gp.Parameter(m, name, domain=domain, records=list(zip(domain.toList(), values)))

    def matrix(name, values):
        return gp.Parameter(
            m,
            name,
            domain=[i, j],
            records=[(f"row{p}", f"col{q}", v) for p, r in enumerate(values, 1) for q, v in enumerate(r, 1)],
        )

    c1, c2, b = vector("c1", j, C1), vector("c2", j, C2), vector("b", i, B)
    a1, a2 = matrix("a1", A1), matrix("a2", A2)

    # Dual of the LP in v for a given x. If it is unbounded, a normalized ray gives a feasibility cut.
    x_fixed = gp.Parameter(m, "x_fixed", domain=j)
    u = gp.Variable(m, "u", type="positive", domain=i)
    slack = gp.Sum(i, (b[i] - gp.Sum(j, a1[i, j] * x_fixed[j])) * u[i])
    dual_feasible = gp.Equation(m, "dual_feasible", domain=j)
    dual_feasible[j] = gp.Sum(i, a2[i, j] * u[i]) >= c2[j]
    subproblem = gp.Model(m, "subproblem", equations=[dual_feasible], problem="LP", sense="min", objective=slack)
    ray_direction = gp.Equation(m, "ray_direction", domain=j)
    ray_direction[j] = gp.Sum(i, a2[i, j] * u[i]) >= 0
    ray_length = gp.Equation(m, "ray_length")
    ray_length[...] = gp.Sum(i, u[i]) == 1
    ray = gp.Model(m, "ray", equations=[ray_direction, ray_length], problem="LP", sense="min", objective=slack)

    x = gp.Variable(m, "x", type="integer", domain=j)
    x.up[j] = 1e6
    t = gp.Variable(m, "t")
    t.up = 1e6
    u_cut = gp.Parameter(m, "u_cut", domain=[k, i])
    optimality = gp.Set(m, "optimality", domain=k)
    feasibility = gp.Set(m, "feasibility", domain=k)
    right_side = gp.Sum(i, u_cut[k, i] * (b[i] - gp.Sum(j, a1[i, j] * x[j])))
    optimality_cut = gp.Equation(m, "optimality_cut", domain=k)
    optimality_cut[optimality[k]] = t <= gp.Sum(j, c1[j] * x[j]) + right_side
    feasibility_cut = gp.Equation(m, "feasibility_cut", domain=k)
    feasibility_cut[feasibility[k]] = right_side >= 0
    master = gp.Model(
        m, "master", equations=[optimality_cut, feasibility_cut], problem="MIP", sense="max", objective=1 * t
    )

    for n in range(1, MAX_CUTS + 1):
        master.solve(options=EXACT)
        assert master.status == gp.ModelStatus.OptimalGlobal
        x_fixed[j] = gp.math.Round(x.l[j])
        ray.solve()
        if ray.status == gp.ModelStatus.OptimalGlobal and ray.objective_value < -1e-9:
            feasibility[f"cut{n}"] = True
        else:
            subproblem.solve()
            assert subproblem.status == gp.ModelStatus.OptimalGlobal
            x_now = x_fixed.toDense()
            if master.objective_value <= x_now @ C1 + subproblem.objective_value + 1e-9:
                return {"objective": master.objective_value, "x": x_now.tolist(), "iterations": n}
            optimality[f"cut{n}"] = True
        u_cut[f"cut{n}", i] = u.l[i]
    raise RuntimeError("cut limit reached")


if __name__ == "__main__":
    print(solve())
