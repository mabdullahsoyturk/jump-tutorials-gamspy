"""Rocket with the largest final altitude (rocket_control.ipynb).

Trapezoidal integration with 800 steps and a free step length. The result is a local optimum.
"""

import gamspy as gp

N = 800
H0, V0, M0, G0 = 1, 0, 1, 1  # initial height, velocity, mass and gravity
T_C, H_C, V_C, M_C = 3.5, 500, 620, 0.6
C = 0.5 * (G0 * H0) ** 0.5  # thrust-to-fuel mass
M_FINAL = M_C * M0
DRAG = 0.5 * V_C * M0 / G0
T_MAX = T_C * G0 * M0


def solve():
    m = gp.Container()
    j = gp.Set(m, "j", records=[f"s{k}" for k in range(1, N + 1)], description="time steps")
    first, last = "s1", f"s{N}"
    step = gp.Variable(m, "step", type="positive")
    step.l = 1 / N
    v = gp.Variable(m, "v", type="positive", domain=j, description="velocity")
    h = gp.Variable(m, "h", domain=j, description="height")
    h.lo[j] = H0
    h.l[j] = H0
    mass = gp.Variable(m, "mass", domain=j)
    mass.lo[j], mass.up[j], mass.l[j] = M_FINAL, M0, M0
    thrust = gp.Variable(m, "thrust", type="positive", domain=j)
    thrust.up[j] = T_MAX
    thrust.l[j] = T_MAX / 2
    v.fx[first], h.fx[first], mass.fx[first], mass.fx[last] = V0, H0, M0, M_FINAL

    def acceleration(k):
        drag = DRAG * gp.math.sqr(v[k]) * gp.math.exp(-H_C * (h[k] - H0) / H0)
        gravity = G0 * gp.math.sqr(H0 / h[k])
        return (thrust[k] - drag) / mass[k] - gravity

    after_start = gp.Ord(j) > 1
    previous = j.lag(1)
    height = gp.Equation(m, "height", domain=j)
    height[j].where[after_start] = h[j] == h[previous] + 0.5 * step * (v[j] + v[previous])
    velocity = gp.Equation(m, "velocity", domain=j)
    velocity[j].where[after_start] = v[j] == v[previous] + 0.5 * step * (acceleration(j) + acceleration(previous))
    fuel = gp.Equation(m, "fuel", domain=j)
    fuel[j].where[after_start] = mass[j] == mass[previous] - 0.5 * step * (thrust[j] + thrust[previous]) / C
    rocket = gp.Model(
        m, "rocket", equations=[height, velocity, fuel], problem="NLP", sense="max", objective=1 * h[last]
    )
    rocket.solve(solver="ipopt", options=gp.Options(time_limit=90))
    assert rocket.status == gp.ModelStatus.OptimalLocal
    return {"objective": rocket.objective_value, "final_time": float(step.toValue()) * N}


if __name__ == "__main__":
    print(solve())
