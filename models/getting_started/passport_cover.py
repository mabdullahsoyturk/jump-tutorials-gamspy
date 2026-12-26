"""Smallest set of passports that gives visa-free access to every country (getting_started_with_data_and_plotting.jl).

Also working_with_data_files.ipynb. The plotting and data-frame parts of these tutorials contain no model.
"""

from pathlib import Path

import gamspy as gp
import pandas as pd

DATA = Path(__file__).parents[2] / "data" / "passport-index-matrix.csv"


def solve():
    table = pd.read_csv(DATA, index_col="Passport")
    access = table.isin([-1, 3]).astype(int)  # -1: the country itself, 3: visa-free
    m = gp.Container()
    c = gp.Set(m, "c", records=list(access.index), description="passports")
    d = gp.Alias(m, "d", c)
    visa_free = gp.Parameter(
        m,
        "visa_free",
        domain=[c, d],
        records=access.stack().reset_index(),
        description="1 if c can enter d without a visa",
    )
    x = gp.Variable(m, "x", type="binary", domain=c, description="passport is held")
    cover = gp.Equation(m, "cover", domain=d, description="every country is reachable")
    cover[d] = gp.Sum(c, visa_free[c, d] * x[c]) >= 1
    model = gp.Model(m, "passports", equations=[cover], problem="MIP", sense="min", objective=gp.Sum(c, x[c]))
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "passports": [k for k, v in x.toDict().items() if v > 0.5]}


if __name__ == "__main__":
    print(solve())
