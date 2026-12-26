"""Round-robin schedule with few back-to-back away games (sports_scheduling.jl).

Upstream stops the minimization after 30 seconds without a proof. It starts from the schedule of the feasibility
model; here it starts from a schedule built with the circle method, which allows CPLEX to prove optimality.
"""

import gamspy as gp

TEAMS = ["Ill", "Ind", "Iowa", "MSU", "NU", "OSU", "Penn", "Purd", "Rtgrs", "UMD", "UMich", "UMN", "UNL", "UW"]
WEEKS = len(TEAMS) - 1


def circle_schedule():
    """Games (home, away, week) of the circle method. The first team meets the others in order."""
    ring = TEAMS[1:]
    games = []
    for week in range(1, WEEKS + 1):
        games.append((TEAMS[0], ring[week - 1], week) if week % 2 else (ring[week - 1], TEAMS[0], week))
        for k in range(1, len(TEAMS) // 2):
            pair = ring[(week - 1 + k) % WEEKS], ring[(week - 1 - k) % WEEKS]
            games.append((*(pair if k % 2 else pair[::-1]), week))
    return games


def solve(time_limit=120):
    m = gp.Container()
    i = gp.Set(m, "i", records=TEAMS, description="teams")
    j = gp.Alias(m, "j", i)
    t = gp.Set(m, "t", records=range(1, WEEKS + 1), description="weeks")
    s = gp.Alias(m, "s", t)
    x = gp.Variable(m, "x", type="binary", domain=[i, j, t], description="1 if i plays j at home in week t")
    x.fx[i, i, t] = 0

    # Fix the schedule of the first team, which plays the others in order, alternating home and away.
    first = TEAMS[0]
    for week, other in enumerate(TEAMS[1:], start=1):
        x.fx[(first, other, week) if week % 2 else (other, first, week)] = 1

    once_a_week = gp.Equation(m, "once_a_week", domain=[i, t])
    once_a_week[i, t] = gp.Sum(j, x[i, j, t] + x[j, i, t]) <= 1
    min_home = gp.Equation(m, "min_home", domain=i)
    min_home[i] = gp.Sum((j, t), x[i, j, t]) >= WEEKS // 2
    max_home = gp.Equation(m, "max_home", domain=i)
    max_home[i] = gp.Sum((j, t), x[i, j, t]) <= WEEKS // 2 + 1
    away_window = gp.Equation(m, "away_window", domain=[i, t], description="at most two away games in three weeks")
    away_window[i, t].where[gp.Ord(t) <= WEEKS - 2] = (
        gp.Sum((j, s), x[j, i, s].where[(gp.Ord(s) >= gp.Ord(t)) & (gp.Ord(s) <= gp.Ord(t) + 2)]) <= 2
    )
    play_once = gp.Equation(m, "play_once", domain=[i, j])
    play_once[i, j].where[gp.Ord(i) < gp.Ord(j)] = gp.Sum(t, x[i, j, t] + x[j, i, t]) == 1
    rules = [once_a_week, min_home, max_home, away_window, play_once]

    # First, any feasible schedule.
    feasibility = gp.Model(m, "schedule", equations=rules, problem="MIP", sense="feasibility")
    feasibility.solve()
    assert feasibility.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    plan = x.toDict()
    away = {
        (team, week): sum(plan[o, team, str(week)] for o in TEAMS) for team in TEAMS for week in range(1, WEEKS + 1)
    }
    first_count = sum(away[team, w - 1] + away[team, w] > 1.5 for team in TEAMS for w in range(2, WEEKS + 1))

    # Then minimize the number of back-to-back away games, starting from the circle method.
    start = gp.Set(m, "start", domain=[i, j, t], records=circle_schedule())
    x.l[i, j, t] = gp.Number(1).where[start[i, j, t]]
    y = gp.Variable(m, "y", type="binary", domain=[i, t], description="1 if i also played away in week t-1")
    y.l[i, t] = gp.math.Max(0, gp.Sum(j, x.l[j, i, t] + x.l[j, i, t.lag(1)]) - 1)
    back_to_back = gp.Equation(m, "back_to_back", domain=[i, t])
    back_to_back[i, t].where[gp.Ord(t) > 1] = y[i, t] >= gp.Sum(j, x[j, i, t] + x[j, i, t.lag(1)]) - 1
    model = gp.Model(
        m, "breaks", equations=[*rules, back_to_back], problem="MIP", sense="min", objective=gp.Sum((i, t), y[i, t])
    )
    model.solve(
        options=gp.Options(relative_optimality_gap=0, time_limit=time_limit),
        solver="CPLEX",
        solver_options={"mipstart": 1, "threads": 4},
    )
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    return {
        "objective": model.objective_value,
        "bound": model.objective_estimation,
        "first_count": first_count,
        "games": round(sum(x.toDict().values())),
    }


if __name__ == "__main__":
    print(solve())
