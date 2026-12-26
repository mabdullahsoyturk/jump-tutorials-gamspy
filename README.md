# JuMP tutorials in GAMSPy

GAMSPy translations of the MIT-licensed tutorials of [JuMP](https://jump.dev), the
modeling language in Julia: linear, integer, conic and nonlinear models, and algorithms
built on them (Benders decomposition, cutting planes, rolling horizon).

Translated from two sources:

- [jump-dev/JuMPTutorials.jl](https://github.com/jump-dev/JuMPTutorials.jl) at commit
  `20410e4920bc1e3ea58736c89d9c0f8b73103d21`: the 23 notebooks.
- [jump-dev/JuMP.jl](https://github.com/jump-dev/JuMP.jl), folder `docs/src/tutorials`, at commit
  `ec6a3d598727ee3bd10fd512837729cf0407b679`: the 30 files that carry an MIT notice.

Where a tutorial exists in both, the newer version from JuMP.jl was used and both files are
named in the table. This is an independent adaptation, not affiliated with the JuMP developers.

## Usage

```sh
uv sync
uv run gamspy install solver ipopt highs --use-uv
uv run python models/linear/sudoku.py   # run one model
uv run pytest -n auto                   # compare every model with its reference value
```

CPLEX and CONOPT come with GAMSPy; the second command adds IPOPT and HiGHS. Several models are larger than the
limits of the demo license, for example `tsp_lazy_constraints` and `space_shuttle_reentry_trajectory`,
and need a full or academic GAMSPy license.

## How the translations are checked

Each model defines `solve()`, which returns its results. The tests compare them with
`oracle/expected.json`. The last column of the table says where the reference comes from:

- `executed`: the original Julia code was run with `oracle/run_upstream.jl` (JuMP with HiGHS, Ipopt, Clarabel,
  SCS, ECOS and GLPK). The results are in `oracle/executed.json`.
- `published`: the number is stated in the tutorial.
- `derived`: computed without GAMSPy (closed form, breadth-first search or scipy), because upstream does not
  solve the model or stops before the optimum.

`oracle/build_expected.py` puts these together. It also contains the tolerance and a note for each model. Random data
of the tutorials was drawn once by the Julia code and stored in `data/`. `data/passport-index-matrix.csv` is a copy
from JuMPTutorials.jl. The series of the rolling horizon tutorial was not copied because its file has no license
notice; `data/rolling_horizon.csv` is synthetic, and the original code was run with it too.

## Notes

- GAMSPy has no semidefinite cone. Semidefinite matrices are written as L L' and solved as NLPs, so the solver
  reports local optima; all of them match the values of the conic solvers.
- Solver callbacks are replaced by loops that solve again after adding a cut.
- `rocket_control` and `space_shuttle_reentry_trajectory` are nonconvex; their results are local optima.
- Some tutorials only state constraints. Small data or an objective was added there, as said in the docstrings.
- Differences from upstream that affect results (wrong sign of the duals in `querying_hessians`, scaling of the
  relaxation in `maxcut`, unlinked binaries and an unchecked infeasible solve in `power_systems`, a sample that is
  not passed to the model in `nonlinear_modelling`) are explained in the models.

## Models

| Model | Description | Translated from | Reference value |
|---|---|---|---|
| [algorithms/benders_decomposition](models/algorithms/benders_decomposition.py) | Benders decomposition of a network design problem (benders_decomposition.jl). | `jump-dev_JuMP.jl/docs/src/tutorials/algorithms/benders_decomposition.jl` | executed |
| [algorithms/pdhg](models/algorithms/pdhg.py) | The small LP solved in the PDHG tutorial, in standard form and as a modeler writes it (pdhg.jl). | `jump-dev_JuMP.jl/docs/src/tutorials/algorithms/pdhg.jl` | executed |
| [algorithms/rolling_horizon](models/algorithms/rolling_horizon.py) | Battery and thermal generation planned over a rolling horizon (rolling_horizon.jl). | `jump-dev_JuMP.jl/docs/src/tutorials/algorithms/rolling_horizon.jl` | executed |
| [algorithms/tsp_lazy_constraints](models/algorithms/tsp_lazy_constraints.py) | Traveling salesperson problem with subtour elimination added on demand (tsp_lazy_constraints.jl). | `jump-dev_JuMP.jl/docs/src/tutorials/algorithms/tsp_lazy_constraints.jl` | executed |
| [conic/experiment_design](models/conic/experiment_design.py) | A-, E- and D-optimal experiment design (experiment_design.jl, also experiment_design.ipynb). | `jump-dev_JuMP.jl/docs/src/tutorials/conic/experiment_design.jl; jump-dev_JuMPTutorials.jl/notebook/modelling/experiment_design.ipynb` | executed |
| [conic/logistic_regression](models/conic/logistic_regression.py) | Logistic regression with l2 and l1 regularization (logistic_regression.jl). | `jump-dev_JuMP.jl/docs/src/tutorials/conic/logistic_regression.jl` | executed |
| [conic/tips_and_tricks_exponential_cone](models/conic/tips_and_tricks_exponential_cone.py) | Exponential, logarithm, log-sum-exp, entropy and relative entropy (second part of tips_and_tricks.jl). | `jump-dev_JuMP.jl/docs/src/tutorials/conic/tips_and_tricks.jl` | executed |
| [conic/tips_and_tricks_power_cone](models/conic/tips_and_tricks_power_cone.py) | Power cone, p-norm and geometric mean (third part of tips_and_tricks.jl). | `jump-dev_JuMP.jl/docs/src/tutorials/conic/tips_and_tricks.jl` | executed |
| [conic/tips_and_tricks_second_order_cone](models/conic/tips_and_tricks_second_order_cone.py) | Second-order cone and rotated second-order cone (first part of tips_and_tricks.jl). | `jump-dev_JuMP.jl/docs/src/tutorials/conic/tips_and_tricks.jl` | executed |
| [conic/tips_and_tricks_semidefinite_cone](models/conic/tips_and_tricks_semidefinite_cone.py) | Eigenvalue, determinant and matrix norm cones (last part of tips_and_tricks.jl). | `jump-dev_JuMP.jl/docs/src/tutorials/conic/tips_and_tricks.jl` | executed |
| [getting_started/debugging](models/getting_started/debugging.py) | Finding the cause of infeasible and unbounded models (debugging.jl). | `jump-dev_JuMP.jl/docs/src/tutorials/getting_started/debugging.jl` | executed |
| [getting_started/design_patterns_for_larger_models](models/getting_started/design_patterns_for_larger_models.py) | One knapsack function with exchangeable variable types (design_patterns_for_larger_models.jl). | `jump-dev_JuMP.jl/docs/src/tutorials/getting_started/design_patterns_for_larger_models.jl` | executed |
| [getting_started/getting_started_with_jump](models/getting_started/getting_started_with_jump.py) | First LP, its duals, an infeasible model and a model in matrix form (getting_started_with_JuMP.jl). | `jump-dev_JuMP.jl/docs/src/tutorials/getting_started/getting_started_with_JuMP.jl; jump-dev_JuMPTutorials.jl/notebook/introduction/getting_started_with_JuMP.ipynb` | executed |
| [getting_started/passport_cover](models/getting_started/passport_cover.py) | Smallest set of passports that gives visa-free access to every country (getting_started_with_data_and_plotting.jl). | `jump-dev_JuMP.jl/docs/src/tutorials/getting_started/getting_started_with_data_and_plotting.jl; jump-dev_JuMPTutorials.jl/notebook/using_JuMP/working_with_data_files.ipynb` | executed |
| [getting_started/sum_if](models/getting_started/sum_if.py) | Flow balance of a sparse graph with a filtered sum (sum_if.jl). | `jump-dev_JuMP.jl/docs/src/tutorials/getting_started/sum_if.jl` | derived |
| [getting_started/tolerances](models/getting_started/tolerances.py) | Feasibility and integrality tolerances and problem scaling (tolerances.jl). | `jump-dev_JuMP.jl/docs/src/tutorials/getting_started/tolerances.jl` | derived |
| [introduction/solvers_and_solutions](models/introduction/solvers_and_solutions.py) | Choosing a solver, passing options and reading the solution status (solvers_and_solutions.ipynb). | `jump-dev_JuMPTutorials.jl/notebook/introduction/solvers_and_solutions.ipynb` | executed |
| [introduction/variables_constraints_objective](models/introduction/variables_constraints_objective.py) | Objective functions in scalar and in vector form (variables_constraints_objective.ipynb). | `jump-dev_JuMPTutorials.jl/notebook/introduction/variables_constraints_objective.ipynb` | executed |
| [linear/finance_combinatorial_auction](models/linear/finance_combinatorial_auction.py) | Combinatorial auction that selects the winning bids (second model of finance.jl). | `jump-dev_JuMP.jl/docs/src/tutorials/linear/finance.jl; jump-dev_JuMPTutorials.jl/notebook/modelling/finance.ipynb` | executed |
| [linear/finance_short_term_financing](models/linear/finance_short_term_financing.py) | Short-term financing with a credit line, commercial paper and excess funds (first model of finance.jl). | `jump-dev_JuMP.jl/docs/src/tutorials/linear/finance.jl; jump-dev_JuMPTutorials.jl/notebook/modelling/finance.ipynb` | executed |
| [linear/geographic_clustering](models/linear/geographic_clustering.py) | Clustering of the 20 largest US cities into 3 groups of similar population (geographic_clustering.jl). | `jump-dev_JuMP.jl/docs/src/tutorials/linear/geographic_clustering.jl; jump-dev_JuMPTutorials.jl/notebook/modelling/geographic_clustering.ipynb` | executed |
| [linear/multiple_solutions](models/linear/multiple_solutions.py) | All symmetric number squares, found one by one with no-good cuts (multiple_solutions.jl). | `jump-dev_JuMP.jl/docs/src/tutorials/linear/multiple_solutions.jl` | published |
| [linear/n_queens](models/linear/n_queens.py) | N-queens problem for a board of size 8 (n-queens.jl). | `jump-dev_JuMP.jl/docs/src/tutorials/linear/n-queens.jl; jump-dev_JuMPTutorials.jl/notebook/modelling/n-queens.ipynb` | derived |
| [linear/network_flows_assignment](models/linear/network_flows_assignment.py) | Assignment of persons to objects with maximum benefit (second model of network_flows.jl). | `jump-dev_JuMP.jl/docs/src/tutorials/linear/network_flows.jl; jump-dev_JuMPTutorials.jl/notebook/modelling/network_flows.ipynb` | executed |
| [linear/network_flows_max_flow](models/linear/network_flows_max_flow.py) | Maximum flow from a source to a sink (third model of network_flows.jl). | `jump-dev_JuMP.jl/docs/src/tutorials/linear/network_flows.jl; jump-dev_JuMPTutorials.jl/notebook/modelling/network_flows.ipynb` | executed |
| [linear/network_flows_shortest_path](models/linear/network_flows_shortest_path.py) | Shortest path as a binary network flow problem (first model of network_flows.jl). | `jump-dev_JuMP.jl/docs/src/tutorials/linear/network_flows.jl; jump-dev_JuMPTutorials.jl/notebook/modelling/network_flows.ipynb` | executed |
| [linear/sports_scheduling](models/linear/sports_scheduling.py) | Round-robin schedule with few back-to-back away games (sports_scheduling.jl). | `jump-dev_JuMP.jl/docs/src/tutorials/linear/sports_scheduling.jl` | derived |
| [linear/sudoku](models/linear/sudoku.py) | Sudoku as a binary program and with all-different constraints (sudoku.jl). | `jump-dev_JuMP.jl/docs/src/tutorials/linear/sudoku.jl; jump-dev_JuMPTutorials.jl/notebook/modelling/sudoku.ipynb` | executed |
| [linear/tips_and_tricks_continuous](models/linear/tips_and_tricks_continuous.py) | Linear reformulations of absolute value, norms, maximum and minimum (first part of tips_and_tricks.jl). | `jump-dev_JuMP.jl/docs/src/tutorials/linear/tips_and_tricks.jl` | derived |
| [linear/tips_and_tricks_discrete](models/linear/tips_and_tricks_discrete.py) | Modulo, logic, disjunctions, indicators and special variable types (second part of tips_and_tricks.jl). | `jump-dev_JuMP.jl/docs/src/tutorials/linear/tips_and_tricks.jl; jump-dev_JuMPTutorials.jl/notebook/optimization_concepts/integer_programming.ipynb` | derived |
| [linear/tips_and_tricks_piecewise_linear](models/linear/tips_and_tricks_piecewise_linear.py) | Piecewise linear approximation of x**2 with an SOS2 variable (last part of tips_and_tricks.jl). | `jump-dev_JuMP.jl/docs/src/tutorials/linear/tips_and_tricks.jl` | derived |
| [modelling/facility_location](models/modelling/facility_location.py) | Uncapacitated and capacitated facility location (facility_location.ipynb). | `jump-dev_JuMPTutorials.jl/notebook/modelling/facility_location.ipynb` | executed |
| [modelling/geometric_problems](models/modelling/geometric_problems.py) | Projection, distance of polyhedra, linear placement and floor planning (geometric_problems.ipynb). | `jump-dev_JuMPTutorials.jl/notebook/modelling/geometric_problems.ipynb` | executed |
| [modelling/maxcut](models/modelling/maxcut.py) | Maximum cut: integer program and semidefinite relaxation (maxcut.ipynb). | `jump-dev_JuMPTutorials.jl/notebook/modelling/maxcut.ipynb` | executed |
| [modelling/power_systems_economic_dispatch](models/modelling/power_systems_economic_dispatch.py) | Economic dispatch of two generators and wind power (first part of power_systems.ipynb). | `jump-dev_JuMPTutorials.jl/notebook/modelling/power_systems.ipynb` | executed |
| [modelling/power_systems_unit_commitment](models/modelling/power_systems_unit_commitment.py) | Unit commitment of two generators for a range of demands (second part of power_systems.ipynb). | `jump-dev_JuMPTutorials.jl/notebook/modelling/power_systems.ipynb` | executed |
| [modelling/problems_on_graphs](models/modelling/problems_on_graphs.py) | Vertex cover, dominating set, matching and colouring (problems_on_graphs.ipynb). | `jump-dev_JuMPTutorials.jl/notebook/modelling/problems_on_graphs.ipynb` | executed |
| [modelling/rocket_control](models/modelling/rocket_control.py) | Rocket with the largest final altitude (rocket_control.ipynb). | `jump-dev_JuMPTutorials.jl/notebook/modelling/rocket_control.ipynb` | executed |
| [nonlinear/nested_problems](models/nonlinear/nested_problems.py) | Bilevel problem whose upper level contains the optimal value of a lower-level problem (nested_problems.jl). | `jump-dev_JuMP.jl/docs/src/tutorials/nonlinear/nested_problems.jl` | executed |
| [nonlinear/portfolio](models/nonlinear/portfolio.py) | Markowitz portfolio with a return target, and the efficient frontier (portfolio.jl, also finance.ipynb). | `jump-dev_JuMP.jl/docs/src/tutorials/nonlinear/portfolio.jl; jump-dev_JuMPTutorials.jl/notebook/modelling/finance.ipynb` | executed |
| [nonlinear/querying_hessians](models/nonlinear/querying_hessians.py) | Jacobian and Hessian of the Lagrangian at the solution of a constrained Rosenbrock problem (querying_hessians.jl). | `jump-dev_JuMP.jl/docs/src/tutorials/nonlinear/querying_hessians.jl` | executed |
| [nonlinear/rosenbrock_derivatives](models/nonlinear/rosenbrock_derivatives.py) | Rosenbrock function with exact first and second derivatives (operator_ad.jl and user_defined_hessians.jl). | `jump-dev_JuMP.jl/docs/src/tutorials/nonlinear/operator_ad.jl; jump-dev_JuMP.jl/docs/src/tutorials/nonlinear/user_defined_hessians.jl` | executed |
| [nonlinear/space_shuttle_reentry_trajectory](models/nonlinear/space_shuttle_reentry_trajectory.py) | Space shuttle reentry trajectory with the largest final latitude (space_shuttle_reentry_trajectory.jl). | `jump-dev_JuMP.jl/docs/src/tutorials/nonlinear/space_shuttle_reentry_trajectory.jl` | executed |
| [optimization_concepts/benders_decomposition](models/optimization_concepts/benders_decomposition.py) | Benders decomposition of a small MIP (benders_decomposition.ipynb and benders_lazy_constraints.ipynb). | `jump-dev_JuMPTutorials.jl/notebook/optimization_concepts/benders_decomposition.ipynb; jump-dev_JuMPTutorials.jl/notebook/optimization_concepts/benders_lazy_constraints.ipynb` | executed |
| [optimization_concepts/conic_programming](models/optimization_concepts/conic_programming.py) | Projection on a hyperplane (primal, dual and squared) and entropy maximization (conic_programming.ipynb). | `jump-dev_JuMPTutorials.jl/notebook/optimization_concepts/conic_programming.ipynb` | executed |
| [optimization_concepts/integer_programming](models/optimization_concepts/integer_programming.py) | Matrix form of a disjunction and of a conditional constraint (integer_programming.ipynb). | `jump-dev_JuMPTutorials.jl/notebook/optimization_concepts/integer_programming.ipynb` | derived |
| [transitioning/transitioning_from_matlab_bounds](models/transitioning/transitioning_from_matlab_bounds.py) | Small model with index-dependent bounds (first example of transitioning_from_matlab.jl). | `jump-dev_JuMP.jl/docs/src/tutorials/transitioning/transitioning_from_matlab.jl` | executed |
| [transitioning/transitioning_from_matlab_robustness](models/transitioning/transitioning_from_matlab_robustness.py) | Random robustness of entanglement of a two-qutrit state (second example of transitioning_from_matlab.jl). | `jump-dev_JuMP.jl/docs/src/tutorials/transitioning/transitioning_from_matlab.jl` | executed |
| [using_jump/nonlinear_modelling](models/using_jump/nonlinear_modelling.py) | Maximum likelihood estimate of a normal distribution, for two samples (nonlinear_modelling.ipynb). | `jump-dev_JuMPTutorials.jl/notebook/using_JuMP/nonlinear_modelling.ipynb` | executed |
| [using_jump/problem_modification](models/using_jump/problem_modification.py) | Changing bounds, coefficients and the objective of an existing model (problem_modification.ipynb). | `jump-dev_JuMPTutorials.jl/notebook/using_JuMP/problem_modification.ipynb` | derived |

## Not translated

Without an optimization model to translate:

- `getting_started/getting_started_with_julia.jl` and `introduction/an_introduction_to_julia.ipynb`: introduction to Julia.
- `getting_started/performance_tips.jl`: performance of Julia and JuMP code.

Parts of translated files:

- `algorithms/pdhg.jl`: the hand-written PDHG solver and its JuMP interface. Its LP is translated.
- `getting_started/getting_started_with_data_and_plotting.jl`, `working_with_data_files.ipynb`: reading files and plotting.
- `using_JuMP/nonlinear_modelling.ipynb`: the first model, which is never solved and has no feasible point.
- `introduction/variables_constraints_objective.ipynb`: cells that only declare variables and constraints.

Excluded because of the license. The following files of `docs/src/tutorials` in JuMP.jl were not translated or
copied.

38 files under MPL-2.0, which is copyleft:

- algorithms: `cutting_stock_column_generation`, `parallelism`, `progressive_hedging`
- applications: `optimal_power_flow`, `two_stage_stochastic`, `web_app`
- conic: `arbitrary_precision`, `chordal_decomposition`, `dualization`, `ellipse_approx`, `ellipse_fitting`, `min_ellipse`, `quantum_discrimination`, `simple_examples`, `start_values`
- linear: `basis`, `callbacks`, `cannery`, `constraint_programming`, `diet`, `facility_location`, `factory_schedule`, `knapsack`, `lp_sensitivity`, `mip_duality`, `multi_commodity_network`, `multi`, `multi_objective_examples`, `multi_objective_knapsack`, `multi_objective_project_planning`, `piecewise_linear`, `transp`, `typed_indices`
- nonlinear: `classifiers`, `complementarity`, `simple_examples`, `tips_and_tricks`, `vector_nonlinear_oracle`

2 files under CC BY-SA 4.0: `applications/power_systems` and `nonlinear/rocket_control`. The models with these names
here are based only on the notebooks in JuMPTutorials.jl, which are distributed under the MIT license.

1 file without a notice, in a repository that is MPL-2.0 by default:
`getting_started/getting_started_with_sets_and_indexing`.

## License

MIT, as the original files. The copyright notices of both sources are kept in [LICENSE](LICENSE).
The models were rewritten for GAMSPy.
