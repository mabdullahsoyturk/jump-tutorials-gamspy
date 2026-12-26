"""Write oracle/expected.json from executed.json, published numbers and closed forms. GAMSPy is not used.

Usage: python oracle/build_expected.py    (needs numpy and scipy)
"""

import json
import math
from collections import deque
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).parents[1]
RUN = json.loads((ROOT / "oracle" / "executed.json").read_text())
JUMP = "jump-dev_JuMP.jl/docs/src/tutorials"
BOOKS = "jump-dev_JuMPTutorials.jl/notebook"
CASES = {}


def case(path, source, kind, expected, note=None, rtol=None, atol=None):
    entry = {"source": source, "kind": kind}
    if note:
        entry["note"] = note
    if rtol:
        entry["rtol"] = rtol
    if atol:
        entry["atol"] = atol
    CASES[f"models/{path}.py"] = {**entry, "expected": expected}


def data(name):
    return json.loads((ROOT / "data" / f"{name}.json").read_text())


def algorithms():
    run = RUN["algorithms/benders_decomposition"]
    case(
        "algorithms/benders_decomposition",
        f"{JUMP}/algorithms/benders_decomposition.jl",
        "executed",
        {
            "objective": run["monolithic"],
            "decomposition": {"objective": run["iterative"], "flow": run["flow"]},
            "with_feasibility_cuts": {"objective": run["feasibility_cuts"], "flow": run["flow"]},
        },
        "The callback variant needs Gurobi with a full licence and was not run.",
    )
    run = RUN["algorithms/pdhg"]
    case(
        "algorithms/pdhg",
        f"{JUMP}/algorithms/pdhg.jl",
        "executed",
        {
            "objective": run[0]["objective"],
            "x": [run[0]["x"][f"x[{k}]"] for k in range(1, 6)],
            "maximize": run[2]["objective"],
            "inequalities": run[1]["objective"],
        },
        "The first-order method of the tutorial stops at a tolerance of about 1e-4.",
        rtol=1e-4,
        atol=1e-4,
    )
    run = RUN["algorithms/rolling_horizon"]
    case(
        "algorithms/rolling_horizon",
        f"{JUMP}/algorithms/rolling_horizon.jl",
        "executed",
        {"objective": run["thermal_cost"]},
        "Upstream code run with the synthetic series of data/rolling_horizon.csv. The objectives of the single windows "
        "depend on which alternative optimum was found before, only the total is compared.",
    )
    case(
        "algorithms/tsp_lazy_constraints",
        f"{JUMP}/algorithms/tsp_lazy_constraints.jl",
        "executed",
        {"objective": RUN["algorithms/tsp_lazy_constraints"]["objective"]},
        "Solved with HiGHS instead of Gurobi.",
    )


def conic():
    run = RUN["conic/experiment_design"]
    case(
        "conic/experiment_design",
        f"{JUMP}/conic/experiment_design.jl; {BOOKS}/modelling/experiment_design.ipynb",
        "executed",
        {
            "objective": run["a_optimal"],
            "e_optimal": run["e_optimal"],
            "d_optimal": run["d_optimal"],
            "d_optimal_np": run["d_optimal_np"],
        },
        "np of the D-optimal design is known to about 1e-4 from the interior-point solver.",
        atol=1e-3,
    )
    run = RUN["conic/logistic_regression"]
    case(
        "conic/logistic_regression",
        f"{JUMP}/conic/logistic_regression.jl",
        "executed",
        {
            "objective": run["l2"],
            "l1": run["l1"],
            "l2_theta": run["l2_theta"],
            "l1_theta": run["l1_theta"],
            "l1_nonzero": run["l1_nonzero"],
        },
        "The coefficients are compared with an absolute tolerance of 1e-4.",
        atol=1e-4,
    )
    run = RUN["conic/tips_and_tricks"]
    source = f"{JUMP}/conic/tips_and_tricks.jl"
    values, target = np.array([1, 2, 3, 4]), np.array([0.45, 1.04, 1.51, 1.97])
    case(
        "conic/tips_and_tricks_second_order_cone",
        source,
        "executed",
        {
            "objective": run["second_order"],
            "x": [1 / 3] * 3,
            "least_squares": run["rotated_second_order"],
            "theta": float(values @ target / (values @ values)),
        },
        "x and theta are closed forms.",
        atol=1e-5,
    )
    names = ["exponential", "logarithm", "log_sum_exp", "entropy", "relative_entropy"]
    case("conic/tips_and_tricks_exponential_cone", source, "executed", {name: run[name] for name in names}, atol=1e-5)
    names = ["power", "p_norm", "geometric_mean"]
    case("conic/tips_and_tricks_power_cone", source, "executed", {name: run[name] for name in names}, atol=1e-5)
    case(
        "conic/tips_and_tricks_semidefinite_cone",
        source,
        "executed",
        {
            "largest_eigenvalue": run["largest_eigenvalue"],
            "root_det": run["root_det_triangle"],
            "log_det": run["log_det_triangle"],
            "nuclear_norm": run["nuclear_norm"],
            "spectral_norm": run["spectral_norm"],
        },
        atol=1e-5,
    )


def shortest_path_length(edges):
    """Number of edges on the shortest path from node 1 to the last node."""
    successors, last = {}, max(max(e) for e in edges)
    for a, b in edges:
        successors.setdefault(a, []).append(b)
    length, queue = {1: 0}, deque([1])
    while queue:
        node = queue.popleft()
        for other in successors.get(node, []):
            if other not in length:
                length[other] = length[node] + 1
                queue.append(other)
    return length[last]


def getting_started():
    run = RUN["getting_started/debugging"]
    case(
        "getting_started/debugging",
        f"{JUMP}/getting_started/debugging.jl",
        "executed",
        {
            "objective": run["objectives"][3],
            "x": run["x"][3]["x"],
            "penalized_objective": run["objectives"][1],
            "violation": run["violation"],
            "relaxation_violation": run["violation"],
        },
    )
    run = RUN["getting_started/design_patterns_for_larger_models"]
    case(
        "getting_started/design_patterns_for_larger_models",
        f"{JUMP}/getting_started/design_patterns_for_larger_models.jl",
        "executed",
        {
            "objective": run["objectives"][0],
            "binary": {k[2:-1]: abs(v) for k, v in run["x"][2].items()},
            "integer": run["objectives"][4],
            "limit_3": run["objectives"][7],
            "negative_capacity": run["objectives"][-1],
        },
    )
    case(
        "getting_started/passport_cover",
        f"{JUMP}/getting_started/getting_started_with_data_and_plotting.jl; "
        f"{BOOKS}/using_JuMP/working_with_data_files.ipynb",
        "executed",
        {"objective": RUN["getting_started/getting_started_with_data_and_plotting"]["objective"]},
        "The set of passports is not unique.",
    )
    run = RUN["getting_started/getting_started_with_jump"]
    case(
        "getting_started/getting_started_with_jump",
        f"{JUMP}/getting_started/getting_started_with_JuMP.jl; {BOOKS}/introduction/getting_started_with_JuMP.ipynb",
        "executed",
        {
            "objective": run["objective"],
            "x": run["x"]["x"],
            "y": run["x"]["y"],
            "duals": [-v for v in run["shadow_price"]],
            "infeasible": run["statuses"][2] == "INFEASIBLE",
            "matrix_objective": run["vector_model"],
        },
        "The sign of shadow_price is reversed, see the comment in the model.",
    )
    graphs = data("sum_if")
    case(
        "getting_started/sum_if",
        f"{JUMP}/getting_started/sum_if.jl",
        "derived",
        {
            "objective": shortest_path_length(graphs["large"]),
            "small_objective": shortest_path_length(graphs["small"]),
            "small_constraints": RUN["getting_started/sum_if"]["small_naive"]["constraints"],
            "large_constraints": RUN["getting_started/sum_if"]["large_naive"]["constraints"],
        },
        "Upstream only solves a feasibility problem; path lengths by breadth-first search on its random graphs.",
    )
    case(
        "getting_started/tolerances",
        f"{JUMP}/getting_started/tolerances.jl",
        "derived",
        {"objective": 1 - 13 * 0.0234 / 2, "big_m": 1, "capacity": [200e6 / 1.78, 200 / 1.78, 200 / 1.78]},
        "Exact solutions. Upstream gives 1 - n eps / 2 for the first model and compares SCS with it.",
    )


def linear():
    case(
        "linear/finance_short_term_financing",
        f"{JUMP}/linear/finance.jl; {BOOKS}/modelling/finance.ipynb",
        "executed",
        {"objective": RUN["linear/finance"]["financing"]},
    )
    case(
        "linear/finance_combinatorial_auction",
        f"{JUMP}/linear/finance.jl; {BOOKS}/modelling/finance.ipynb",
        "executed",
        {"objective": RUN["linear/finance"]["auction"]},
    )
    case(
        "linear/geographic_clustering",
        f"{JUMP}/linear/geographic_clustering.jl; {BOOKS}/modelling/geographic_clustering.ipynb",
        "executed",
        {"objective": RUN["linear/geographic_clustering"]["objective"]},
    )
    case(
        "linear/multiple_solutions",
        f"{JUMP}/linear/multiple_solutions.jl",
        "published",
        {"count": 20},
        "Upstream lists the solutions with Gurobi; the count is stated in its text.",
    )
    case(
        "linear/n_queens",
        f"{JUMP}/linear/n-queens.jl; {BOOKS}/modelling/n-queens.ipynb",
        "derived",
        {"queens": 8, "rows": 8, "columns": 8, "diagonals": 8, "antidiagonals": 8},
        "Eight queens on eight different rows, columns and diagonals. The solution is not unique.",
    )
    run, source = RUN["linear/network_flows"], f"{JUMP}/linear/network_flows.jl; {BOOKS}/modelling/network_flows.ipynb"
    for name in ("shortest_path", "assignment", "max_flow"):
        case(f"linear/network_flows_{name}", source, "executed", {"objective": run[name]})
    case(
        "linear/sports_scheduling",
        f"{JUMP}/linear/sports_scheduling.jl",
        "derived",
        {"objective": (14 - 2) / 2, "games": 14 * 13 // 2},
        "A single round robin of n teams has at least n - 2 breaks, and half of them are away breaks because each week "
        f"has as many home as away games. Upstream stops HiGHS after 30 seconds; the run gave the objective "
        f"{RUN['linear/sports_scheduling']['objective']:.0f} with the bound "
        f"{RUN['linear/sports_scheduling']['bound']:.0f}.",
    )
    case(
        "linear/sudoku",
        f"{JUMP}/linear/sudoku.jl; {BOOKS}/modelling/sudoku.ipynb",
        "executed",
        {"grid": RUN["linear/sudoku"]["grid"]},
    )
    tips = f"{JUMP}/linear/tips_and_tricks.jl"
    case(
        "linear/tips_and_tricks_continuous",
        tips,
        "derived",
        LINEAR_TIPS["continuous"],
        "Upstream only states the constraints; data and objectives were added, the values follow by hand.",
    )
    case(
        "linear/tips_and_tricks_discrete",
        f"{tips}; {BOOKS}/optimization_concepts/integer_programming.ipynb",
        "derived",
        LINEAR_TIPS["discrete"],
        "Upstream only states the constraints; data and objectives were added, the values follow by hand.",
    )
    case(
        "linear/tips_and_tricks_piecewise_linear",
        tips,
        "derived",
        LINEAR_TIPS["piecewise"],
        "Largest value of the interpolation of x^2 on its breakpoints, and the interpolated value at 0.75.",
    )


def nonlinear():
    run = RUN["nonlinear/nested_problems"]
    case(
        "nonlinear/nested_problems",
        f"{JUMP}/nonlinear/nested_problems.jl",
        "executed",
        {"objective": run["objective"], "x": run["x"], "y": run["y"]},
        "The objective is flat around the optimum; x agrees to 5e-5. The objective found here is slightly smaller.",
        rtol=1e-4,
    )
    run = RUN["nonlinear/portfolio"]
    case(
        "nonlinear/portfolio",
        f"{JUMP}/nonlinear/portfolio.jl; {BOOKS}/modelling/finance.ipynb",
        "executed",
        {"objective": run["variance"], "x": run["x"], "frontier_return": run["frontier_return"][1:]},
        "The variance limits of the upstream frontier start at the inexact Ipopt minimum, so the returns "
        "differ by 2e-5.",
        rtol=5e-5,
    )
    run = RUN["nonlinear/querying_hessians"]
    x1, x2 = run["x"]
    y2 = run["dual"][1]
    hessian = [[2 + 1200 * x1**2 - 400 * x2 - 2 * y2, -400 * x1 - 2 * y2], [-400 * x1 - 2 * y2, 200 - 2 * y2]]
    case(
        "nonlinear/querying_hessians",
        f"{JUMP}/nonlinear/querying_hessians.jl",
        "executed",
        {
            "objective": run["objective"],
            "x": run["x"],
            "duals": run["dual"],
            "jacobian": run["jacobian"],
            "hessian": hessian,
            "hessian_upstream": run["hessian"],
            "eigenvalues_upstream": run["eigenvalues"],
        },
        "Upstream issue: the duals enter its Hessian of the Lagrangian with the wrong sign. 'hessian' is the analytic "
        "Hessian of f - y'g at the upstream solution. The first constraint is inactive.",
        rtol=1e-5,
        atol=1e-5,
    )
    run = RUN["nonlinear/operator_ad"]
    case(
        "nonlinear/rosenbrock_derivatives",
        f"{JUMP}/nonlinear/operator_ad.jl; {JUMP}/nonlinear/user_defined_hessians.jl",
        "executed",
        {"objective": 0, "x": run["x"], "gradient": run["gradient"], "hessian": run["hessian"]},
    )
    run = RUN["nonlinear/space_shuttle_reentry_trajectory"]
    case(
        "nonlinear/space_shuttle_reentry_trajectory",
        f"{JUMP}/nonlinear/space_shuttle_reentry_trajectory.jl",
        "executed",
        {"objective": run["objective"], "latitude_deg": run["latitude_deg"]},
        "Local optimum, same solver (Ipopt).",
    )


def transitioning():
    run, source = RUN["transitioning/transitioning_from_matlab"], f"{JUMP}/transitioning/transitioning_from_matlab.jl"
    case("transitioning/transitioning_from_matlab_bounds", source, "executed", {"objective": run["bounds_objective"]})
    case(
        "transitioning/transitioning_from_matlab_robustness",
        source,
        "executed",
        {"objective": run["robustness"][0]},
        "Random state of the upstream run, stored in data/robustness.json.",
    )


def disjunction_and_conditional():
    """Optimal values of the two small MIPs in optimization_concepts/integer_programming.py, by enumerating y."""
    a, b = np.array([[4, 1, 2], [1, 5, 1], [2, 2, 6]]), np.array([12, 15, 18])
    c, d = np.array([[1, 6, 1], [5, 1, 3], [1, 1, 2]]), np.array([10, 14, 7])
    box = [(0, 4)] * 3
    systems = {1: linprog(np.ones(3), -a, -b, bounds=box).fun, 0: linprog(np.ones(3), -c, -d, bounds=box).fun}
    y = min(systems, key=systems.get)
    limited = -linprog(-np.ones(3), a, b, bounds=box).fun + 8
    return {
        "objective": systems[y],
        "disjunction_y": y,
        "conditional": max(limited, 12),
        "conditional_y": int(limited > 12),
    }


def notebooks():
    run = RUN["introduction/variables_constraints_objective"]["objectives"]
    case(
        "introduction/variables_constraints_objective",
        f"{BOOKS}/introduction/variables_constraints_objective.ipynb",
        "executed",
        {"objective": run[1], "scalar_objective": run[0]},
    )
    run = RUN["introduction/solvers_and_solutions"]
    case(
        "introduction/solvers_and_solutions",
        f"{BOOKS}/introduction/solvers_and_solutions.ipynb",
        "executed",
        {"objective": run["objectives"][0], "objectives": run["objectives"][:3], "infeasible": True},
    )
    case(
        "using_jump/problem_modification",
        f"{BOOKS}/using_JuMP/problem_modification.ipynb",
        "derived",
        {"smallest_x": [3, 2, 5, -7], "largest_x": [1 / 2, 1 / 3, 10], "objectives": [4, 83, 61, 11]},
        "Upstream does not solve the modified models; the values follow by hand.",
    )
    run = RUN["using_jump/nonlinear_modelling"]["log_likelihood"]
    samples, expected = data("nonlinear_modelling"), {}
    for name in ("first", "second"):
        sample = np.array(samples[name])
        expected[name] = {"mean": float(sample.mean()), "variance": float(sample.var())}
    expected["first"]["log_likelihood"], expected["second"]["log_likelihood"] = run
    case(
        "using_jump/nonlinear_modelling",
        f"{BOOKS}/using_JuMP/nonlinear_modelling.ipynb",
        "executed",
        {"objective": run[0], **expected},
        "Mean and variance are the closed form of the estimate. Upstream issue: the second sample is never passed to "
        "the model; the oracle runner adds the missing set_value.",
    )
    case(
        "optimization_concepts/integer_programming",
        f"{BOOKS}/optimization_concepts/integer_programming.ipynb",
        "derived",
        disjunction_and_conditional(),
        "Upstream only states the constraints. Reference: scipy linprog for each value of the binary variable.",
    )
    run = RUN["optimization_concepts/conic_programming"]
    case(
        "optimization_concepts/conic_programming",
        f"{BOOKS}/optimization_concepts/conic_programming.ipynb",
        "executed",
        {name: run[name] for name in ("projection", "projection_dual", "projection_squared", "entropy")},
        "ECOS and Clarabel stop at a relative accuracy of about 1e-5 for the entropy problem.",
        rtol=1e-5,
    )
    run = RUN["optimization_concepts/benders_decomposition"]["loop"]
    case(
        "optimization_concepts/benders_decomposition",
        f"{BOOKS}/optimization_concepts/benders_decomposition.ipynb; "
        f"{BOOKS}/optimization_concepts/benders_lazy_constraints.ipynb",
        "executed",
        {"objective": run["objective"], "x": run["x"]},
    )
    case(
        "modelling/rocket_control",
        f"{BOOKS}/modelling/rocket_control.ipynb",
        "executed",
        {"objective": RUN["modelling/rocket_control"]["objective"]},
        "Local optimum. The saved notebook output shows the same value; the local optimum found here is 3e-6 higher.",
        rtol=1e-5,
    )
    run = RUN["modelling/problems_on_graphs"]
    case(
        "modelling/problems_on_graphs",
        f"{BOOKS}/modelling/problems_on_graphs.ipynb",
        "executed",
        {name: run[name] for name in ("vertex_cover", "dominating_set", "matching", "k_colouring")},
    )
    run = RUN["modelling/power_systems"]
    cost = "Total cost($)"
    case(
        "modelling/power_systems_economic_dispatch",
        f"{BOOKS}/modelling/power_systems.ipynb",
        "executed",
        {
            "objective": run["economic_dispatch"],
            "cost_scale": run["cost_scale"][cost],
            "demand_scale": [*run["demand_scale"][cost][:-1], None],
            "demand_scale_wind": [*run["demand_scale"]["Dispatch of Wind(MW)"][:-1], None],
            "in_place": run["inplace"],
        },
        "Upstream issue: a demand of 2250 MW exceeds the capacity of 2200 MW, but the status is not checked and the "
        f"infeasible solve is tabulated with the cost {run['demand_scale'][cost][-1]:.0f}.",
    )
    fixed_on = run["unit_commitment"][cost]
    # With u linked to g, generator 2 may be off: cheapest cost with only generator 1, or with both.
    linked = []
    for k in range(2, 15):
        demand = 150 * k
        alone = 50 * demand if demand <= 1200 else math.inf
        linked.append(min(alone, fixed_on[k - 2]))
    case(
        "modelling/power_systems_unit_commitment",
        f"{BOOKS}/modelling/power_systems.ipynb",
        "executed",
        {"objective": fixed_on[8], "as_coded": [*fixed_on, None], "linked": [*linked, None]},
        "Upstream issue: the binary variable is not linked to the output, so the code repeats the economic "
        "dispatch. The 'linked' values are derived by comparing the two useful commitments.",
    )
    run = RUN["modelling/maxcut"]
    case(
        "modelling/maxcut",
        f"{BOOKS}/modelling/maxcut.ipynb",
        "executed",
        {"objective": run["milp"], "relaxation": 2 * run["sdp"], "relaxation_upstream": run["sdp"]},
        "Upstream issue: the weights are stored once but scaled for a symmetric matrix, so its relaxation value 3.09 "
        "is below the maximum cut 6. SCS is accurate to about 1e-5.",
        rtol=1e-5,
    )
    run = RUN["modelling/geometric_problems"]
    names = ("projection", "polyhedra_distance", "linear_placement", "floor_planning")
    case(
        "modelling/geometric_problems",
        f"{BOOKS}/modelling/geometric_problems.ipynb",
        "executed",
        {name: run[name] for name in names},
    )
    run = RUN["modelling/facility_location"]
    case(
        "modelling/facility_location",
        f"{BOOKS}/modelling/facility_location.ipynb",
        "executed",
        {"uncapacitated": run["uncapacitated"], "capacitated": run["capacitated"]},
    )


LINEAR_TIPS = {
    "continuous": {"absolute_value": [3, 3, 3], "one_norm": 2, "infinity_norm": 1, "maximum": 5, "minimum": 2},
    "discrete": {
        "modulo": [2, 3],
        "days_and_hours": [2, 2],
        "boolean": {"or": [0, 1, 1, 1], "and": [0, 0, 0, 1], "not": [1, 1, 0, 0], "implies": [0, 0, 1, 1]},
        "disjunction": [12, 12],
        "indicator": {
            "active_1_z_0": [20, 20],
            "active_1_z_1": [1, 1],
            "active_0_z_0": [1, 1],
            "active_0_z_1": [20, 20],
        },
        "semicontinuous": [[0, 0], [1, 1], [1.5, 1.5]],
        "semi_integer": [[0, 0], [5, 5], [6, 6]],
        "special_ordered_sets": [5, 6],
    },
    "piecewise": {"objective": 4, "x": 2, "y_at_0.75": 0.625},
}

if __name__ == "__main__":
    for part in (algorithms, conic, getting_started, linear, nonlinear, transitioning, notebooks):
        part()
    (ROOT / "oracle" / "expected.json").write_text(json.dumps(CASES, indent=1, ensure_ascii=False) + "\n")
    print(len(CASES), "cases")
