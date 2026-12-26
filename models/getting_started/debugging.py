"""Finding the cause of infeasible and unbounded models (debugging.jl)."""

import gamspy as gp

INFEASIBLE = (gp.ModelStatus.InfeasibleGlobal, gp.ModelStatus.InfeasibleNoSolution)
UNBOUNDED = (gp.ModelStatus.Unbounded, gp.ModelStatus.UnboundedNoSolution)


def solve():
    m = gp.Container()
    x = gp.Variable(m, "x", type="positive")
    con = gp.Equation(m, "con")
    con[...] = 2 * x - 1 <= -2

    infeasible = gp.Model(m, "infeasible", equations=[con], problem="LP", sense="max", objective=2 * x + 1)
    infeasible.solve()
    assert infeasible.status in INFEASIBLE

    # Relax the constraint and pay for the violation, once by hand and once with the built-in relaxation.
    slack = gp.Variable(m, "slack", type="positive", description="violation of con")
    soft = gp.Equation(m, "soft")
    soft[...] = 2 * x - 1 - slack <= -2
    penalized = gp.Model(m, "penalized", equations=[soft], problem="LP", sense="max", objective=2 * x + 1 - slack)
    penalized.solve()
    violation = slack.toValue()
    relaxation = infeasible.feasibilityRelaxation()
    relaxation.solve()

    unbounded = gp.Model(m, "unbounded", equations=[], problem="LP", sense="max", objective=2 * x + 1)
    # Presolve only finds "infeasible or unbounded", so it is switched off to get the exact status.
    unbounded.solve(solver="cplex", solver_options={"preind": 0, "lpmethod": 1})
    assert unbounded.status in UNBOUNDED

    # A bound on the objective makes the model bounded and shows which variable grows.
    capped = gp.Variable(m, "capped")
    capped.up = 10000
    link = gp.Equation(m, "link")
    link[...] = capped <= 2 * x + 1
    bounded = gp.Model(m, "bounded", equations=[link], problem="LP", sense="max", objective=capped)
    bounded.solve()
    return {
        "objective": bounded.objective_value,
        "x": float(x.toValue()),
        "penalized_objective": penalized.objective_value,
        "violation": float(violation),
        "relaxation_violation": float(relaxation.violation.toValue()),
    }


if __name__ == "__main__":
    print(solve())
