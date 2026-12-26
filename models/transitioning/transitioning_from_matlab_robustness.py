"""Random robustness of entanglement of a two-qutrit state (second example of transitioning_from_matlab.jl).

Smallest lambda for which the partial transpose of rho plus lambda I is positive semidefinite. Upstream uses the
Hermitian semidefinite cone. Here the matrix is written as L L^H with a complex lower triangular L, split into its real
and imaginary parts, and the problem is solved as an NLP.
"""

import json
from pathlib import Path

import gamspy as gp
import numpy as np

DATA = Path(__file__).parents[2] / "data" / "robustness.json"
D = 3


def solve():
    data = json.loads(DATA.read_text())
    rho = np.array(data["re"]) + 1j * np.array(data["im"])
    partial = rho.reshape(D, D, D, D).transpose(2, 1, 0, 3).reshape(D * D, D * D)

    m = gp.Container()
    i = gp.Set(m, "i", records=[f"i{k}" for k in range(1, D * D + 1)])
    j, k = gp.Alias(m, "j", i), gp.Alias(m, "k", i)
    re = gp.Parameter(m, "re", domain=[i, j], records=partial.real)
    im = gp.Parameter(m, "im", domain=[i, j], records=partial.imag)
    lam = gp.Variable(m, "lam")
    lam.l = 1
    a = gp.Variable(m, "a", domain=[i, j], description="real part of L")
    b = gp.Variable(m, "b", domain=[i, j], description="imaginary part of L")
    a.fx[i, j].where[gp.Ord(j) > gp.Ord(i)] = 0
    b.fx[i, j].where[gp.Ord(j) >= gp.Ord(i)] = 0
    a.lo[i, i] = 0
    a.l[i, i] = 1

    lower = gp.Ord(j) <= gp.Ord(i)
    real_part = gp.Equation(m, "real_part", domain=[i, j])
    real_part[i, j].where[lower] = re[i, j] + lam.where[gp.Ord(i) == gp.Ord(j)] == gp.Sum(
        k, a[i, k] * a[j, k] + b[i, k] * b[j, k]
    )
    imaginary_part = gp.Equation(m, "imaginary_part", domain=[i, j])
    imaginary_part[i, j].where[gp.Ord(j) < gp.Ord(i)] = im[i, j] == gp.Sum(k, b[i, k] * a[j, k] - a[i, k] * b[j, k])
    model = gp.Model(
        m, "robustness", equations=[real_part, imaginary_part], problem="NLP", sense="min", objective=1 * lam
    )
    model.solve(solver="conopt")
    assert model.status == gp.ModelStatus.OptimalLocal
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
