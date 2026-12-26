"""Benders decomposition of a network design problem (benders_decomposition.jl).

At most 11 arcs may be opened to send flow from node 1 to node 8. The file contains the monolithic model and the four
decompositions of the tutorial. The solver callback that adds lazy constraints becomes the same iterative cut loop. In
the variant with feasibility cuts the subproblem requires a positive flow; when it is infeasible, the cut comes from
a phase-one problem that minimizes the violation instead of from an unbounded dual ray.
"""

import gamspy as gp

CAPACITY = [
    ("1", "2", 3),
    ("1", "3", 2),
    ("1", "4", 2),
    ("2", "5", 5),
    ("2", "6", 1),
    ("3", "5", 1),
    ("3", "6", 3),
    ("3", "7", 1),
    ("4", "6", 1),
    ("5", "8", 4),
    ("6", "8", 2),
    ("7", "8", 4),
]
EXACT = gp.Options(relative_optimality_gap=0)


class Benders:
    """First stage: choose arcs x. Second stage: maximize the flow y over the chosen arcs."""

    def __init__(self, min_flow=None):
        self.m = m = gp.Container()
        self.i = i = gp.Set(m, "i", records=range(1, 9), description="nodes, 1 is the source and 8 the sink")
        self.j = j = gp.Alias(m, "j", i)
        capacity = gp.Parameter(m, "capacity", domain=[i, j], records=CAPACITY)
        inner = (gp.Ord(i) > 1) & (gp.Ord(i) < gp.Card(i))

        self.x = x = gp.Variable(m, "x", type="binary", domain=[i, j], description="1 if the arc is open")
        self.y = y = gp.Variable(m, "y", type="positive", domain=[i, j], description="flow")
        budget = gp.Equation(m, "budget")
        budget[...] = gp.Sum((i, j), x[i, j]) <= 11
        balance = gp.Equation(m, "balance", domain=i)
        balance[i].where[inner] = gp.Sum(j, y[i, j]) == gp.Sum(j, y[j, i])
        open_arc = gp.Equation(m, "open_arc", domain=[i, j])
        open_arc[i, j] = y[i, j] <= capacity[i, j] * x[i, j]
        self.build_cost = 0.1 * gp.Sum((i, j), x[i, j])
        flow = gp.Sum(j, y["1", j])
        self.monolithic = gp.Model(
            m,
            "monolithic",
            equations=[budget, balance, open_arc],
            problem="MIP",
            sense="min",
            objective=self.build_cost - flow,
        )

        # Second stage. x_bar holds the first-stage decision, so the marginals of `linking` are the cut coefficients.
        self.x_bar = x_bar = gp.Parameter(m, "x_bar", domain=[i, j])
        x_copy = gp.Variable(m, "x_copy", domain=[i, j])
        self.linking = linking = gp.Equation(m, "linking", domain=[i, j])
        linking[i, j] = x_copy[i, j] == x_bar[i, j]
        open_copy = gp.Equation(m, "open_copy", domain=[i, j])
        open_copy[i, j] = y[i, j] <= capacity[i, j] * x_copy[i, j]
        second = [balance, linking, open_copy]
        if min_flow is not None:
            missing = gp.Variable(m, "missing", type="positive", description="violation of the minimum flow")
            some_flow = gp.Equation(m, "some_flow")
            some_flow[...] = gp.Sum((i, j), y[i, j]) >= min_flow
            some_flow_relaxed = gp.Equation(m, "some_flow_relaxed")
            some_flow_relaxed[...] = gp.Sum((i, j), y[i, j]) + missing >= min_flow
            self.phase_one = gp.Model(
                m, "phase_one", equations=[*second, some_flow_relaxed], problem="LP", sense="min", objective=missing
            )
            self.relaxed = gp.Model(m, "relaxed", equations=second, problem="LP", sense="min", objective=-flow)
            second = [*second, some_flow]
        self.second_stage = gp.Model(m, "second_stage", equations=second, problem="LP", sense="min", objective=-flow)

        # First stage with a pool of optimality and feasibility cuts.
        k = gp.Set(m, "k", records=[f"cut{n}" for n in range(1, 301)], description="iterations")
        self.optimality = gp.Set(m, "optimality", domain=k)
        self.feasibility = gp.Set(m, "feasibility", domain=k)
        self.value = gp.Parameter(m, "value", domain=k)
        self.slope = gp.Parameter(m, "slope", domain=[k, i, j])
        self.point = gp.Parameter(m, "point", domain=[k, i, j])
        self.theta = theta = gp.Variable(m, "theta", description="bound on the second-stage cost")
        theta.lo = -sum(c for _, _, c in CAPACITY)
        plane = self.value[k] + gp.Sum((i, j), self.slope[k, i, j] * (x[i, j] - self.point[k, i, j]))
        optimality_cut = gp.Equation(m, "optimality_cut", domain=k)
        optimality_cut[self.optimality[k]] = theta >= plane
        feasibility_cut = gp.Equation(m, "feasibility_cut", domain=k)
        feasibility_cut[self.feasibility[k]] = plane <= 0
        self.first_stage = gp.Model(
            m,
            "first_stage",
            equations=[budget, optimality_cut, feasibility_cut],
            problem="MIP",
            sense="min",
            objective=self.build_cost + theta,
        )

    def solve_monolithic(self):
        self.monolithic.solve(options=EXACT)
        assert self.monolithic.status == gp.ModelStatus.OptimalGlobal
        return self.monolithic.objective_value

    def add_cut(self, pool, model):
        i, j = self.i, self.j
        self.cuts += 1
        label = f"cut{self.cuts}"
        pool[label] = True
        self.value[label] = model.objective_value
        self.slope[label, i, j] = self.linking.m[i, j]
        self.point[label, i, j] = self.x_bar[i, j]

    def run(self):
        i, j = self.i, self.j
        cuts = {"optimality": 0, "feasibility": 0}
        self.cuts = 0
        for iteration in range(1, 151):
            self.first_stage.solve(options=EXACT)
            assert self.first_stage.status == gp.ModelStatus.OptimalGlobal
            lower_bound = self.first_stage.objective_value
            self.x_bar[i, j] = gp.math.Round(self.x.l[i, j])
            self.second_stage.solve()
            if self.second_stage.status == gp.ModelStatus.OptimalGlobal:
                upper_bound = lower_bound - self.theta.toValue() + self.second_stage.objective_value
                if abs(upper_bound - lower_bound) / abs(upper_bound) < 1e-6:
                    flow = -self.second_stage.objective_value
                    return {"objective": lower_bound, "flow": flow, "iterations": iteration, "cuts": cuts}
                self.add_cut(self.optimality, self.second_stage)
                cuts["optimality"] += 1
            else:
                self.phase_one.solve()
                assert self.phase_one.status == gp.ModelStatus.OptimalGlobal
                self.add_cut(self.feasibility, self.phase_one)
                # Not needed for correctness: without the minimum flow the second stage is a relaxation, so its
                # optimality cut is valid too. It cuts the number of iterations from 95 to 8.
                self.relaxed.solve()
                self.add_cut(self.optimality, self.relaxed)
                cuts["feasibility"] += 1
        raise RuntimeError("Benders decomposition did not converge")


def solve():
    plain = Benders()
    objective = plain.solve_monolithic()
    decomposition = plain.run()
    with_feasibility_cuts = Benders(min_flow=1).run()
    assert with_feasibility_cuts["cuts"]["feasibility"] > 0
    return {
        "objective": objective,
        "decomposition": decomposition,
        "with_feasibility_cuts": with_feasibility_cuts,
    }


if __name__ == "__main__":
    print(solve())
