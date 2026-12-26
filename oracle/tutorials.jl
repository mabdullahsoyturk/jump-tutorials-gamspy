# One task per GAMSPy model (or group of models from the same tutorial). Included by run_upstream.jl.

# ---------------------------------------------------------------------------------------------- JuMP.jl/docs

task("algorithms/benders_decomposition") do
    mod = run_tutorial(
        "algorithms/benders_decomposition.jl";
        replace = [
            "\niterative_solution == monolithic_solution\n" => "\niterative_objective = objective_value(first_stage_model)\n",
            "\nTest.@test inplace_solution == monolithic_solution" => "\ninplace_objective = objective_value(first_stage_model)",
        ],
    )
    return Dict(
        "monolithic" => first(objectives()),
        "iterative" => ev(mod, "iterative_objective"),
        "callback" => ev(mod, "objective_value(lazy_first_stage_model)"),
        "inplace" => ev(mod, "inplace_objective"),
        "feasibility_cuts" => ev(mod, "objective_value(first_stage_model)"),
        "has_gurobi" => ev(mod, "HAS_GUROBI"),
        "flow" => ev(mod, "-solve_second_stage(second_stage_model, x_optimal).obj"),
    )
end

task("algorithms/pdhg") do
    run_tutorial("algorithms/pdhg.jl")
    return [Dict("objective" => r["objective"], "x" => r["x"]) for r in Recorder.LOG]
end

task("algorithms/rolling_horizon") do
    # The CSV file next to the tutorial has no licence header of its own, so a synthetic week is used instead.
    mod = run_tutorial(
        "algorithms/rolling_horizon.jl";
        replace = ["joinpath(@__DIR__, \"rolling_horizon.csv\")" => repr(joinpath(ROOT, "data", "rolling_horizon.csv"))],
    )
    return Dict("window_objectives" => objectives(), "thermal_cost" => 50 * ev(mod, "sum(sol_complete[:p])"))
end

task("algorithms/tsp_lazy_constraints") do
    # 5050 binary variables exceed the restricted Gurobi licence; the tutorial then falls back to HiGHS.
    mod = run_tutorial(
        "algorithms/tsp_lazy_constraints.jl";
        replace = ["HAS_GUROBI = try" => "HAS_GUROBI = false && try", "optimize!(lazy_model)" => "", "assert_is_solved_and_feasible(lazy_model)" => "", "objective_value(lazy_model)" => "", "time_lazy = solve_time(lazy_model)" => ""],
    )
    freeze("tsp_lazy_constraints"; x = ev(mod, "X"), y = ev(mod, "Y"))
    return Dict("objective" => last(objectives()), "solves" => length(Recorder.LOG))
end

task("conic/experiment_design") do
    mod = run_tutorial("conic/experiment_design.jl")
    freeze("experiment_design"; v = rows(ev(mod, "V")))
    return Dict(
        "a_optimal" => ev(mod, "objective_value(aOpt)"),
        "e_optimal" => ev(mod, "objective_value(eOpt)"),
        "d_optimal" => ev(mod, "objective_value(dOpt)"),
        "d_optimal_np" => ev(mod, "value.(np)"),
    )
end

task("conic/logistic_regression") do
    mod = run_tutorial("conic/logistic_regression.jl")
    freeze("logistic_regression"; x = rows(ev(mod, "X")), y = ev(mod, "y"))
    return Dict(
        "l2" => ev(mod, "objective_value(model)"),
        "l1" => ev(mod, "objective_value(sparse_model)"),
        "l1_nonzero" => ev(mod, "count_nonzero(θ♯)"),
        "l1_theta" => ev(mod, "θ♯"),
        "l2_theta" => ev(mod, "value.(model[:θ])"),
    )
end

task("conic/tips_and_tricks") do
    mod = run_tutorial(
        "conic/tips_and_tricks.jl";
        replace = [
            "A, b = randn(m, n), rand(m, 1)" => "A, b = randn(m, n), rand(m, 1); A_entropy = A",
            "x = rand(5);" => "x = rand(5); x_norm = x;",
        ],
    )
    freeze(
        "conic_tips_and_tricks";
        x0 = ev(mod, "x0"),
        entropy_a = rows(ev(mod, "A_entropy")),
        entropy_b = ev(mod, "vec(b)"),
        p_norm_x = ev(mod, "x_norm"),
    )
    names = [
        "second_order", "rotated_second_order", "exponential", "logarithm", "log_sum_exp", "entropy",
        "relative_entropy", "power", "p_norm", "largest_eigenvalue", "geometric_mean", "root_det_square",
        "root_det_triangle", "log_det_square", "log_det_triangle", "nuclear_norm", "spectral_norm",
    ]
    return Dict(names .=> objectives())
end

task("getting_started/debugging") do
    mod = run_tutorial("getting_started/debugging.jl")
    return Dict(
        "statuses" => statuses(),
        "objectives" => objectives(),
        "x" => [haskey(r, "x") ? r["x"] : nothing for r in Recorder.LOG],
        "violation" => ev(mod, "maximum(value, values(map))"),
    )
end

task("getting_started/design_patterns_for_larger_models") do
    run_tutorial("getting_started/design_patterns_for_larger_models.jl"; replace = ["JuMP.optimize!(model)" => "Main.Recorder.optimize!(model)"])
    return Dict(
        "objectives" => objectives(),
        "statuses" => statuses(),
        "x" => [get(r, "x", nothing) for r in Recorder.LOG],
    )
end

task("getting_started/getting_started_with_data_and_plotting") do
    mod = run_tutorial("getting_started/getting_started_with_data_and_plotting.jl"; skip = r"Plots")
    return Dict("objective" => ev(mod, "objective_value(model)"))
end

task("getting_started/getting_started_with_jump") do
    mod = run_tutorial(
        "getting_started/getting_started_with_JuMP.jl";
        replace = ["\nshadow_price(c1)" => "\nc1_price = shadow_price(c1)", "\nshadow_price(c2)" => "\nc2_price = shadow_price(c2)"],
    )
    first_lp = Recorder.LOG[1]
    return Dict(
        "objective" => first_lp["objective"],
        "x" => first_lp["x"],
        "shadow_price" => [ev(mod, "c1_price"), ev(mod, "c2_price")],
        "statuses" => statuses(),
        "vector_model" => last(objectives()),
    )
end

task("getting_started/sum_if") do
    Random.seed!(1)
    mod = run_tutorial(
        "getting_started/sum_if.jl";
        skip = r"Plots|elapsed|run_times|for factor|factors|1_000|a, b = ",
        replace = ["nodes, edges, demand = build_random_graph(4, 8)" => "nodes, edges, demand = build_random_graph(4, 8); small = (nodes, edges, demand)"],
        seed = 1,
    )
    # Build and solve the naive and the cached model for the graph of the text and one with 1000 nodes.
    Core.eval(mod, :(import HiGHS))
    Core.eval(mod, Meta.parse("""begin
        large = build_random_graph(1_000, 2_000)
        function run_graph(build, graph)
            model = build(graph...)
            set_optimizer(model, HiGHS.Optimizer)
            set_silent(model)
            optimize!(model)
            return Dict(
                "status" => string(termination_status(model)),
                "variables" => num_variables(model),
                "constraints" => num_constraints(model; count_variable_in_set_constraints = false),
            )
        end
    end"""))
    graph(name) = [[first(e), last(e)] for e in ev(mod, "$name[2]")]
    freeze("sum_if"; small = graph("small"), large = graph("large"))
    return Dict(
        "$(size)_$(build)" => ev(mod, "run_graph(build_$(build)_model, $size)") for size in ("small", "large"),
        build in ("naive", "cached")
    )
end

task("getting_started/tolerances") do
    mod = run_tutorial(
        "getting_started/tolerances.jl";
        # the assertion depends on the HiGHS version; the installed one rounds x to 1.0
        replace = ["@assert isapprox(value(x), 1.000001)" => "x_not_rounded = value(x)"],
    )
    return Dict(
        "statuses" => statuses(),
        "objectives" => objectives(),
        "x" => [haskey(r, "x") && length(r["x"]) < 10 ? r["x"] : nothing for r in Recorder.LOG],
    )
end

task("linear/finance") do
    mod = run_tutorial("linear/finance.jl")
    return Dict(
        "financing" => ev(mod, "objective_value(financing)"),
        "auction" => ev(mod, "objective_value(auction)"),
        "auction_y" => ev(mod, "value.(y)"),
    )
end

task("linear/geographic_clustering") do
    mod = run_tutorial("linear/geographic_clustering.jl")
    return Dict("objective" => ev(mod, "objective_value(model)"), "group" => ev(mod, "cities.group"))
end

task("linear/multiple_solutions") do
    mod = run_tutorial("linear/multiple_solutions.jl")
    return Dict(
        "has_gurobi" => ev(mod, "HAS_GUROBI"),
        "count" => ev(mod, "result_count(model)"),
        "solutions" => [rows(s) for s in ev(mod, "solutions")],
    )
end

task("linear/n_queens") do
    mod = run_tutorial("linear/n-queens.jl")
    return Dict("statuses" => statuses(), "queens" => ev(mod, "sum(round.(Int, value.(x)))"))
end

task("linear/network_flows") do
    mod = run_tutorial("linear/network_flows.jl")
    return Dict(
        "shortest_path" => ev(mod, "objective_value(shortest_path)"),
        "path" => rows(ev(mod, "round.(Int, value.(x))")),
        "assignment" => ev(mod, "objective_value(assignment)"),
        "max_flow" => ev(mod, "objective_value(max_flow)"),
    )
end

task("linear/sports_scheduling") do
    mod = run_tutorial(
        "linear/sports_scheduling.jl";
        replace = ["m = rand(M)" => "m = \"Ill\"", "@assert termination_status(model) == TIME_LIMIT" => ""],
    )
    return Dict(
        "statuses" => statuses(),
        "objective" => ev(mod, "objective_value(model)"),
        "bound" => ev(mod, "objective_bound(model)"),
    )
end

task("linear/sudoku") do
    mod = run_tutorial("linear/sudoku.jl")
    return Dict("grid" => rows(ev(mod, "sol")), "same" => ev(mod, "sol == csp_sol"))
end

task("nonlinear/nested_problems") do
    mod = run_tutorial("nonlinear/nested_problems.jl")
    return Dict("objective" => ev(mod, "objective_value(model)"), "x" => ev(mod, "value.(x)"), "y" => ev(mod, "y"))
end

task("nonlinear/operator_ad") do
    # Only the AD packages differ between the variants; Enzyme and DifferentiationInterface are not installed.
    mod = run_tutorial("nonlinear/operator_ad.jl"; skip = r"Enzyme|enzyme|DifferentiationInterface|di_")
    freeze("operator_ad"; x = ev(mod, "x"))
    return Dict(
        "objectives" => objectives(),
        "x" => ev(mod, "analytic_rosenbrock()"),
        "value" => ev(mod, "f(x...)"),
        "gradient" => ev(mod, "fdiff_g"),
        "hessian" => rows(ev(mod, "[fdiff_H[max(i, j), min(i, j)] for i in 1:2, j in 1:2]")),
    )
end

task("nonlinear/portfolio") do
    mod = run_tutorial("nonlinear/portfolio.jl"; skip = r"Plots|objective_space|decision_space")
    return Dict(
        "variance" => ev(mod, "scalar_variance"),
        "return" => ev(mod, "scalar_return"),
        "x" => collect(values(sort(collect(Recorder.LOG[1]["x"])))) .|> last,
        "frontier_variance" => ev(mod, "[value(variance; result = i) for i in 1:result_count(model)]"),
        "frontier_return" => ev(mod, "[value(expected_return; result = i) for i in 1:result_count(model)]"),
    )
end

task("nonlinear/querying_hessians") do
    mod = run_tutorial("nonlinear/querying_hessians.jl")
    return Dict(
        "objective" => ev(mod, "objective_value(model)"),
        "x" => ev(mod, "value.(all_variables(model))"),
        "hessian" => rows(ev(mod, "H_star")),
        "jacobian" => rows(ev(mod, "Matrix(compute_optimal_jacobian(model))")),
        "eigenvalues" => ev(mod, "LinearAlgebra.eigvals(H_star)"),
        "dual" => ev(mod, "dual.([g_1, g_2])"),
        "unit_hessian" => rows(ev(mod, "analytic_hessian([1, 1], 1, [1, 1])")),
    )
end

task("nonlinear/space_shuttle_reentry_trajectory") do
    mod = run_tutorial("nonlinear/space_shuttle_reentry_trajectory.jl"; skip = r"Plots|plt|const integration_rule_")
    return Dict("objective" => ev(mod, "objective_value(model)"), "latitude_deg" => ev(mod, "rad2deg(objective_value(model))"))
end

task("nonlinear/user_defined_hessians") do
    mod = run_tutorial("nonlinear/user_defined_hessians.jl")
    return Dict("objective" => ev(mod, "objective_value(model)"), "x" => ev(mod, "value.(x)"))
end

task("transitioning/transitioning_from_matlab") do
    mod = run_tutorial(
        "transitioning/transitioning_from_matlab.jl";
        replace = [
            "ρ = random_state_pure(d^2)" => "ρ = random_state_pure(d^2); global rho = ρ",
            "objective_value(model)" => "bounds_objective = objective_value(model)",
        ],
        seed = 1234,
    )
    # The last expression of the tutorial solves for d = 3.
    result = ev(mod, "robustness_jump(3)")
    rho = ev(mod, "Matrix(rho)")
    freeze("robustness"; re = rows(real(rho)), im = rows(imag(rho)))
    return Dict("bounds_objective" => ev(mod, "bounds_objective"), "robustness" => collect(result))
end

# ------------------------------------------------------------------------------------------ JuMPTutorials.jl

task("introduction/variables_constraints_objective") do
    run_tutorial("introduction/variables_constraints_objective.ipynb")
    return Dict("objectives" => objectives())
end

task("introduction/solvers_and_solutions") do
    run_tutorial("introduction/solvers_and_solutions.ipynb")
    return Dict("objectives" => objectives(), "statuses" => statuses())
end

task("using_jump/nonlinear_modelling") do
    # The notebook redraws `data` but never passes it to the model, so its second solve repeats the first one.
    # `set_value` is added here to solve for the new sample.
    mod = run_tutorial(
        "using_JuMP/nonlinear_modelling.ipynb";
        replace = [
            "data = randn(n)\noptimize!(mle)" => "data = randn(n)\nset_value.(problem_data, data)\noptimize!(mle)",
            "n = 1_000\ndata = randn(n)\n" => "n = 1_000\ndata = randn(n)\ndata_1 = data\n",
        ],
    )
    freeze("nonlinear_modelling"; first = ev(mod, "data_1"), second = ev(mod, "data"), mean = ev(mod, "μ0"), std = ev(mod, "σ0"))
    return Dict("log_likelihood" => objectives(), "x" => [r["x"] for r in Recorder.LOG])
end

task("optimization_concepts/benders_decomposition") do
    mod = run_tutorial("optimization_concepts/benders_decomposition.ipynb"; replace = ["fs_x_current == fm_current" => "fs_x_current ≈ fm_current"])
    loop = Dict("objective" => ev(mod, "value(t)"), "x" => ev(mod, "value.(x)"))
    mod = run_tutorial("optimization_concepts/benders_lazy_constraints.ipynb")
    lazy = Dict("objective" => ev(mod, "value(t)"), "x" => ev(mod, "value.(x)"))
    return Dict("loop" => loop, "lazy" => lazy)
end

task("optimization_concepts/conic_programming") do
    mod = run_tutorial(
        "optimization_concepts/conic_programming.ipynb";
        replace = ["using LinearAlgebra\nusing SCS" => "using SCS", "A = [3 2 4;" => "A_entropy = A; A = [3 2 4;"],
    )
    freeze(
        "conic_programming";
        u0 = ev(mod, "u0"),
        p = ev(mod, "p"),
        q = ev(mod, "q"),
        entropy_a = rows(ev(mod, "A_entropy")),
        entropy_b = ev(mod, "vec(b)"),
    )
    return Dict(["projection", "projection_dual", "projection_squared", "entropy", "largest_eigenvalue"] .=> objectives())
end

task("modelling/rocket_control") do
    run_tutorial("modelling/rocket_control.ipynb"; skip = r"Gadfly|plot|draw")
    return Dict("objective" => last(objectives()))
end

task("modelling/problems_on_graphs") do
    run_tutorial("modelling/problems_on_graphs.ipynb"; replace = ["using LightGraphs" => "using Graphs"])
    return Dict(["vertex_cover", "dominating_set", "matching", "k_colouring"] .=> objectives())
end

task("modelling/power_systems") do
    mod = run_tutorial("modelling/power_systems.ipynb"; skip = r"ENV")
    table(name) = Dict(string(c) => ev(mod, "$name[!, $(repr(string(c)))]") for c in ev(mod, "names($name)"))
    return Dict(
        "economic_dispatch" => first(objectives()),
        "cost_scale" => table("c_g_scale_df"),
        "demand_scale" => table("demandscale_df"),
        "unit_commitment" => table("uc_df"),
        "inplace" => first(ev(mod, "solve_ed_inplace(2.0)")),
    )
end

task("modelling/maxcut") do
    # Clarabel replaces SCS, whose default tolerance is too loose for a comparison.
    mod = run_tutorial(
        "modelling/maxcut.ipynb";
        skip = r"GraphPlot|nodecolor|all_node_colors|Colors",
        replace = [
            "using LightGraphs" => "using Graphs",
            "LightGraphs.AbstractGraph" => "Graphs.AbstractGraph",
            "import SCS" => "import Clarabel",
            "optimizer_with_attributes(SCS.Optimizer, \"verbose\" => 0)" => "optimizer_with_attributes(Clarabel.Optimizer, \"verbose\" => false)",
        ],
    )
    return Dict("milp" => first(objectives()), "sdp" => ev(mod, "objective_value(sdp_max_cut)"), "y" => rows(ev(mod, "value.(Y)")))
end

task("modelling/geometric_problems") do
    mod = run_tutorial(
        "modelling/geometric_problems.ipynb";
        skip = r"Gadfly|DataFrames|df|plt = plot\(df|draw|figs\s*=",
        replace = [
            "D = DataFrame(x = value.(x), y = value.(y), x2 = value.(x) .+ value.(w), y2 = value.(y) .+ value.(h))" => "",
            "local plt = plot(D, xmin = :x, ymin = :y, xmax = :x2, ymax = :y2, Geom.rect)" => "",
            "push!(figs, plt)" => "",
            "x = rand(10)\na = rand(10)" => "x = rand(10); x_point = x\na = rand(10); a_plane = a",
            "b = rand()" => "b = rand(); b_plane = b",
        ],
    )
    freeze(
        "geometric_problems";
        point = ev(mod, "x_point"),
        a = ev(mod, "a_plane"),
        b = ev(mod, "b_plane"),
        a_1 = rows(ev(mod, "A_1")),
        a_2 = rows(ev(mod, "A_2")),
        b_1 = ev(mod, "b_1"),
        b_2 = ev(mod, "b_2"),
    )
    values = objectives()
    return Dict(
        "projection" => values[1],
        "polyhedra_distance" => values[2],
        "linear_placement" => values[3],
        "floor_planning" => values[4:7],
        "statuses" => statuses(),
    )
end

task("modelling/facility_location") do
    mod = run_tutorial("modelling/facility_location.ipynb"; skip = r"Plots|scatter|plot|display")
    freeze(
        "facility_location";
        clients = [ev(mod, "Xc"), ev(mod, "Yc")],
        facilities = [ev(mod, "Xf"), ev(mod, "Yf")],
        demand = ev(mod, "a"),
        capacity = ev(mod, "q"),
    )
    return Dict("uncapacitated" => ev(mod, "objective_value(ufl)"), "capacitated" => ev(mod, "objective_value(cfl)"))
end
