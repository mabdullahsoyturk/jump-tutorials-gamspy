"""Space shuttle reentry trajectory with the largest final latitude (space_shuttle_reentry_trajectory.jl).

Rectangular integration with 503 knots and a fixed time step of 4 seconds, as upstream. The result is a local optimum.
"""

from math import pi, radians

import gamspy as gp

N, STEP = 503, 4.0
G0 = 32.174  # gravity at sea level (ft/s^2)
MASS = 203000.0 / G0  # slug
RHO0, H_REF = 0.002378, 23800.0
EARTH_RADIUS, MU = 20902900.0, 0.14076539e17
AREA = 2690.0
A0, A1 = -0.20704, 0.029244
B0, B1, B2 = 0.07854, -0.61592e-2, 0.621408e-3

# variable: (start, end, lower bound, upper bound); an end value of None is free
STATES = {
    "h": (2.6, 0.8, 0, None),  # altitude (100000 ft)
    "phi": (0, None, None, None),  # longitude
    "theta": (0, None, radians(-89), radians(89)),  # latitude
    "v": (2.56, 0.25, 1e-4, None),  # velocity (10000 ft/s)
    "gamma": (radians(-1), radians(-5), radians(-89), radians(89)),  # flight path angle
    "psi": (radians(90), None, None, None),  # azimuth
}


def solve():
    m = gp.Container()
    j = gp.Set(m, "j", records=[f"k{n}" for n in range(1, N + 1)], description="knots")
    last = f"k{N}"
    progress = (gp.Ord(j) - 1) / (N - 1)
    state = {}
    for name, (start, end, lower, upper) in STATES.items():
        var = state[name] = gp.Variable(m, f"s_{name}", domain=j)
        if lower is not None:
            var.lo[j] = lower
        if upper is not None:
            var.up[j] = upper
        var.l[j] = start + ((start if end is None else end) - start) * progress
        var.fx["k1"] = start
        if end is not None:
            var.fx[last] = end
    alpha = gp.Variable(m, "alpha", domain=j, description="angle of attack")
    alpha.lo[j], alpha.up[j] = radians(-90), radians(90)
    beta = gp.Variable(m, "beta", domain=j, description="bank angle")
    beta.lo[j], beta.up[j] = radians(-89), radians(1)

    sin, cos, sqr = gp.math.sin, gp.math.cos, gp.math.sqr
    h, v = 1e5 * state["h"][j], 1e4 * state["v"][j]
    theta, gamma, psi = state["theta"][j], state["gamma"][j], state["psi"][j]
    degrees = alpha[j] * 180 / pi
    pressure = 0.5 * AREA * RHO0 * gp.math.exp(-h / H_REF) * sqr(v)
    lift = (A0 + A1 * degrees) * pressure
    drag = (B0 + B1 * degrees + B2 * sqr(degrees)) * pressure
    radius = EARTH_RADIUS + h
    gravity = MU / sqr(radius)
    derivative = {
        "h": v * sin(gamma) / 1e5,
        "phi": v / radius * cos(gamma) * sin(psi) / cos(theta),
        "theta": v / radius * cos(gamma) * cos(psi),
        "v": (-drag / MASS - gravity * sin(gamma)) / 1e4,
        "gamma": lift / (MASS * v) * cos(beta[j]) + cos(gamma) * (v / radius - gravity / v),
        "psi": lift * sin(beta[j]) / (MASS * v * cos(gamma))
        + v / (radius * cos(theta)) * cos(gamma) * sin(psi) * sin(theta),
    }
    dynamics = []
    for name, var in state.items():
        step = gp.Equation(m, f"d_{name}", domain=j)
        step[j].where[gp.Ord(j) < gp.Card(j)] = var[j.lead(1)] == var[j] + STEP * derivative[name]
        dynamics.append(step)
    shuttle = gp.Model(m, "shuttle", equations=dynamics, problem="NLP", sense="max", objective=1 * state["theta"][last])
    shuttle.solve(solver="ipopt", options=gp.Options(time_limit=90))
    assert shuttle.status == gp.ModelStatus.OptimalLocal
    return {"objective": shuttle.objective_value, "latitude_deg": shuttle.objective_value * 180 / pi}


if __name__ == "__main__":
    print(solve())
