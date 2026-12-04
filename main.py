"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date", "games": [...]}) from /input/<id>.in
and writes {"ranked": [...]} to /output/<id>.out.

Method, fitted from the kit's 12 public practice snapshots and their
outcomes (a logistic model over per-game growth features; see README):
  * platform drift -- the median log change of daily visits across all
    games -- identifies the week kind. A strongly negative drift means a
    week where nothing broke out, so the answer is the empty list.
  * every eligible game (visits < 25,000) gets a breakout probability
    from its growth shape: log-linear slope and curvature of daily
    visits, recent level, favorites share, session length, age, and how
    its recent days compare with its earlier ones.
  * the top few by probability are picked, more in a viral week (up to
    10) than in a quiet week (3), because extra wrong picks dilute the
    score when only a couple of games break out.

Pure standard library, deterministic: no randomness, no network.
"""

import glob
import json
import math
import os
import statistics
import sys

# Logistic weights fitted on the 12 public practice snapshots
# (leave-one-case-out dev score 72/96 at the 0.4 bar; see README).
# Order of the features below.
WEIGHTS = [
    -8.166583,  # const
    0.424604,   # loglast3
    -0.026872,  # loglast7
    -0.310244,  # grow
    1.124058,   # slope
    -1.612667,  # curv
    1.122566,   # fav
    0.057808,   # sess
    -0.925917,  # logdays
    -0.389887,  # logvis
    3.579399,   # drift
    0.207306,   # spike
    -0.145331,  # inc
    1.197369,   # lastday
    0.6975,     # new
    0.857939,   # slope_x_drift
    -1.477167,  # slope7
    1.664276,   # slope1
    1.587268,   # rel
    -2.226871,  # cv
    -0.098128,  # quad
    -1.533899,  # deriv_end
    0.165768,   # spike_fade
    0.772765,   # lastday_rel
    0.181348,   # active
    1.47428,    # recent_share
    0.140393,   # fav_x_slope
    0.117666,   # sess_x_slope
    -0.616988,   # sum_over_vis
]

FEATURES = [
    "loglast3", "loglast7", "grow", "slope", "curv", "fav", "sess",
    "logdays", "logvis", "drift", "spike", "inc", "lastday", "new",
    "slope_x_drift", "slope7", "slope1", "rel", "cv", "quad",
    "deriv_end", "spike_fade", "lastday_rel", "active", "recent_share",
    "fav_x_slope", "sess_x_slope", "sum_over_vis",
]


def _linfit(xs, ys):
    """Least-squares line; returns (slope, intercept)."""
    n = len(xs)
    sx = sum(xs)
    sy = sum(ys)
    sxx = sum(x * x for x in xs)
    sxy = sum(x * y for x, y in zip(xs, ys))
    den = n * sxx - sx * sx
    if den == 0:
        return 0.0, (sy / n if n else 0.0)
    slope = (n * sxy - sx * sy) / den
    return slope, (sy - slope * sx) / n


def _quadfit(xs, ys):
    """Least-squares quadratic; returns (a, b, c) for a*t^2 + b*t + c."""
    n = len(xs)
    s0 = float(n)
    s1 = sum(xs)
    s2 = sum(x * x for x in xs)
    s3 = sum(x ** 3 for x in xs)
    s4 = sum(x ** 4 for x in xs)
    t0 = sum(ys)
    t1 = sum(x * y for x, y in zip(xs, ys))
    t2 = sum(x * x * y for x, y in zip(xs, ys))
    # Gaussian elimination on the 3x3 normal equations.
    m = [[s4, s3, s2, t2], [s3, s2, s1, t1], [s2, s1, s0, t0]]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            return 0.0, 0.0, 0.0
        m[col], m[piv] = m[piv], m[col]
        for r in range(col + 1, 3):
            f = m[r][col] / m[col][col]
            for c in range(col, 4):
                m[r][c] -= f * m[col][c]
    out = [0.0, 0.0, 0.0]
    for r in (2, 1, 0):
        s = m[r][3] - sum(m[r][c] * out[c] for c in range(r + 1, 3))
        out[r] = s / m[r][r]
    return out[0], out[1], out[2]


def _mean(vals):
    return sum(vals) / len(vals) if vals else 0.0


def _std(vals):
    if not vals:
        return 0.0
    mu = _mean(vals)
    return math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals))


def game_features(game, drift):
    """Growth-shape features for one game, in FEATURES order."""
    d = game["daily_visits"]
    n = len(d)
    visits = game["visits"]
    last3 = _mean(d[-3:])
    last7 = _mean(d[-7:])
    first7 = _mean(d[:7])
    total = sum(d)
    mean_d = total / n if n else 0.0

    pts = [(i, math.log(v)) for i, v in enumerate(d) if v > 0]
    if len(pts) >= 2:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        slope, _ = _linfit(xs, ys)
        half = len(pts) // 2
        if half >= 2:
            s1, _ = _linfit(xs[:half], ys[:half])
        else:
            s1 = slope
        if len(pts) - half >= 2:
            s2, _ = _linfit(xs[half:], ys[half:])
        else:
            s2 = slope
        curv = s2 - s1
    else:
        slope = 0.0
        curv = 0.0

    if len(pts) >= 4:
        xs = [p[0] for p in pts[-7:]]
        ys = [p[1] for p in pts[-7:]]
        slope7, _ = _linfit(xs, ys)
        head = pts[:7]
        if len(head) >= 2:
            slope1, _ = _linfit([p[0] for p in head], [p[1] for p in head])
        else:
            slope1 = 0.0
    else:
        slope7 = slope
        slope1 = slope

    if len(pts) >= 5:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        a, b, _ = _quadfit(xs, ys)
        quad = a
        deriv_end = 2.0 * a * 13.0 + b
    else:
        quad = 0.0
        deriv_end = slope

    inc_num = 0
    inc_den = 0
    for i in range(1, n):
        if d[i - 1] > 0:
            inc_den += 1
            if d[i] > d[i - 1]:
                inc_num += 1
    inc = inc_num / max(1, inc_den)

    first_nz = n
    for i, v in enumerate(d):
        if v > 0:
            first_nz = i
            break

    fav = game["favorites"] / max(1, visits)
    sess = game["avg_session_min"]
    f = {
        "loglast3": math.log(last3 + 1.0),
        "loglast7": math.log(last7 + 1.0),
        "grow": math.log((last7 + 1.0) / (first7 + 1.0)),
        "slope": slope,
        "curv": curv,
        "fav": fav,
        "sess": sess,
        "logdays": math.log(game["days_since_release"]),
        "logvis": math.log(visits + 1.0),
        "drift": drift,
        "spike": (max(d) / mean_d) if total > 0 else 0.0,
        "inc": inc,
        "lastday": math.log(d[-1] + 1.0) if n else 0.0,
        "new": 1.0 if game["days_since_release"] <= 4 else 0.0,
        "slope_x_drift": slope * drift,
        "slope7": slope7,
        "slope1": slope1,
        "rel": math.log((last3 + 1.0) / (mean_d + 1.0)),
        "cv": _std(d) / (mean_d + 1e-9),
        "quad": quad,
        "deriv_end": deriv_end,
        "spike_fade": math.log((max(d[:-3]) + 1.0) / (last3 + 1.0)) if n > 3 else 0.0,
        "lastday_rel": math.log(((d[-1] + 1.0) if n else 1.0) / (last3 + 1.0)),
        "active": float(n - first_nz),
        "recent_share": math.log((sum(d[-3:]) + 1.0) / (total + 1.0)),
        "fav_x_slope": fav * slope,
        "sess_x_slope": sess * slope,
        "sum_over_vis": math.log((total + 1.0) / (visits + 1.0)),
    }
    return [f[k] for k in FEATURES]


def breakout_prob(feat_values):
    z = WEIGHTS[0]
    for w, v in zip(WEIGHTS[1:], feat_values):
        z += w * v
    if z > 30.0:
        z = 30.0
    elif z < -30.0:
        z = -30.0
    return 1.0 / (1.0 + math.exp(-z))


def platform_drift(games):
    """Median log change from the first 3 to the last 3 daily visits."""
    ratios = []
    for g in games:
        d = g["daily_visits"]
        a = _mean(d[:3])
        b = _mean(d[-3:])
        if a > 0:
            ratios.append(math.log((b + 1.0) / (a + 1.0)))
    if not ratios:
        return 0.0
    return statistics.median(ratios)


def rank_snapshot(snapshot):
    """Return the ranked list of game ids for one snapshot."""
    games = snapshot["games"]
    drift = platform_drift(games)
    # A week whose platform is falling hard has no breakouts: the
    # practice no-breakout weeks drift near -0.22, quiet weeks near -0.1.
    if drift < -0.15:
        return []
    if drift > 0.2:
        limit = 10  # viral week: 11-18 breakouts, fill the list
    elif drift > 0.0:
        limit = 6   # normal week: 4-8 breakouts
    else:
        limit = 3   # quiet week: 2-4 breakouts; extra picks dilute
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        p = breakout_prob(game_features(g, drift))
        scored.append((p, g["id"]))
    # Highest probability first; id breaks ties so output is stable.
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in scored[:limit]]


def run_case(in_path, out_path):
    with open(in_path) as f:
        snapshot = json.load(f)
    ranked = rank_snapshot(snapshot)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"ranked": ranked}, f)


def main():
    if len(sys.argv) > 1:
        # One case, as the grader runs it: main.py <id>
        case = sys.argv[1]
        run_case("/input/%s.in" % case, "/output/%s.out" % case)
    else:
        # No argument: handle every mounted case, as the kit's local
        # grader and the smallest-sweetheart entry do.
        for in_path in sorted(glob.glob("/input/*.in")):
            case = os.path.basename(in_path)[:-3]
            run_case(in_path, "/output/%s.out" % case)


if __name__ == "__main__":
    main()
