# Run the original JuMP tutorials and record their results.
#
#   julia --project=<env> oracle/run_upstream.jl <checkout of JuMP.jl> <checkout of JuMPTutorials.jl> [name ...]
#
# The code of each tutorial is evaluated in its own module. Expressions that only plot are skipped, and the few
# text replacements needed to run a tutorial are listed next to it below. `optimize!` is wrapped so that every
# solve is recorded; the wrapper also sets the MIP gap of HiGHS to zero. Results go to oracle/executed.json, and
# the random data drawn by the tutorials to data/*.json, from where both this file's results and the GAMSPy models
# take them.

using JuMP
import JSON, REPL, Random

const ROOT = dirname(@__DIR__)
const DOCS = joinpath(abspath(ARGS[1]), "docs", "src", "tutorials")
const NOTEBOOKS = joinpath(abspath(ARGS[2]), "notebook")
const ONLY = ARGS[3:end]
const RESULTS_FILE = joinpath(ROOT, "oracle", "executed.json")
const RESULTS = isfile(RESULTS_FILE) ? JSON.parsefile(RESULTS_FILE; dicttype = Dict{String,Any}) : Dict{String,Any}()

const PLOTTING = r"Plots|StatsPlots|Gadfly|GraphPlot|gplot|nodecolor|nodefillc|scatter|draw\(|plot|Colors|colorant|Pkg|figs|plt|DataFrame\(x|df\.|print_macro"

module Recorder
import JuMP
const LOG = Any[]
function optimize!(model; kwargs...)
    if JuMP.mode(model) != JuMP.DIRECT && JuMP.solver_name(model) == "HiGHS"
        JuMP.set_attribute(model, "mip_rel_gap", 0.0)
        JuMP.set_attribute(model, "mip_abs_gap", 0.0)
    end
    JuMP.optimize!(model; kwargs...)
    record = Dict{String,Any}("status" => string(JuMP.termination_status(model)))
    if JuMP.has_values(model)
        try
            record["objective"] = JuMP.objective_value(model)
        catch
        end
        record["x"] = Dict(JuMP.name(v) => JuMP.value(v) for v in JuMP.all_variables(model))
    end
    push!(LOG, record)
    return
end
end

function run_cell(mod, text, path, skip)
    mapexpr(ex) = occursin(skip, string(ex)) ? nothing : REPL.softscope(ex)
    return Base.invokelatest(Base.include_string, mapexpr, mod, text, path)
end

"Evaluate a tutorial and return the module that holds its variables."
function run_tutorial(path; replace = Pair[], skip = PLOTTING, seed = nothing)
    empty!(Recorder.LOG)
    mod = Core.eval(Main, Expr(:module, true, gensym(:Tutorial), Expr(:block)))
    Core.eval(mod, :(import Main.Recorder: optimize!))
    if seed !== nothing
        Random.seed!(seed)
    end
    if endswith(path, ".ipynb")
        cells = [join(c["source"]) for c in JSON.parsefile(joinpath(NOTEBOOKS, path))["cells"] if c["cell_type"] == "code"]
    else
        cells = [read(joinpath(DOCS, path), String)]
    end
    for (from, to) in replace
        any(contains(c, from) for c in cells) || error("$path: nothing to replace for $from")
        cells = [Base.replace(c, from => to) for c in cells]
    end
    for cell in cells
        try
            redirect_stdout(devnull) do
                run_cell(mod, cell, joinpath(endswith(path, ".ipynb") ? NOTEBOOKS : DOCS, path), skip)
            end
        catch err
            endswith(path, ".ipynb") || rethrow()
            @warn "$path: a cell raised an error" exception = err cell = first(cell, 200)
        end
    end
    return mod
end

"Evaluate an expression with the variables of a tutorial."
ev(mod, code) = Base.invokelatest(Core.eval, mod, Meta.parse(code))
objectives() = [get(r, "objective", nothing) for r in Recorder.LOG]
statuses() = [r["status"] for r in Recorder.LOG]
rows(A::AbstractMatrix) = [collect(A[i, :]) for i in axes(A, 1)]

function freeze(name; data...)
    open(joinpath(ROOT, "data", name * ".json"), "w") do io
        return println(io, JSON.json(Dict(string(k) => v for (k, v) in data)))
    end
    return
end

const TASKS = Pair{String,Function}[]
task(f, name) = push!(TASKS, name => f)

include("tutorials.jl")

for (name, f) in TASKS
    if isempty(ONLY) || name in ONLY
        local result
        time = @elapsed try
            result = f()
        catch err
            println(rpad(name, 45), "FAILED: ", first(sprint(showerror, err, catch_backtrace()), 3000))
            continue
        end
        println(rpad(name, 45), round(time; digits = 1), " s")
        RESULTS[name] = result
        open(io -> JSON.print(io, RESULTS, 1), RESULTS_FILE, "w")
    end
end
