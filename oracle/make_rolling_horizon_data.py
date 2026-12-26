"""Draw the synthetic week in data/rolling_horizon.csv (demand in MW, solar availability per unit).

The CSV file next to the upstream tutorial carries no licence notice of its own in a repository that is MPL-2.0 by
default, so it is not copied. This series has the same columns and a similar shape.
"""

import csv
from pathlib import Path

import numpy as np

rng = np.random.default_rng(0)
hour = np.tile(np.arange(24), 7)
day = np.repeat(np.arange(1, 8), 24)
demand = 65 - 15 * np.cos(2 * np.pi * (hour - 4) / 24) + 10 * np.exp(-((hour - 19) ** 2) / 8) + rng.normal(0, 2, 168)
cloud = rng.uniform(0.4, 1.0, 7)[day - 1]
solar = np.clip(np.sin(np.pi * (hour - 6) / 13), 0, None) * (hour > 6) * (hour < 19) * cloud * 0.8

with open(Path(__file__).resolve().parent.parent / "data" / "rolling_horizon.csv", "w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["day", "hour", "demand_MW", "solar_pu"])
    for row in zip(day, hour, demand, solar):
        writer.writerow([row[0], row[1], f"{row[2]:.1f}", f"{row[3]:.3f}"])
