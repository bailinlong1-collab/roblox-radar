#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Input / output contract:
  The program is run once per grading batch, not once per snapshot. It
  reads every "*.in" file in the input directory -- the directory named
  by the MAKEFUN_INPUT_DIR environment variable when that is set, else
  /input -- and for each one writes a "<name>.out" file into the output
  directory (MAKEFUN_OUTPUT_DIR, else /output). Each input file is one
  snapshot, {"games": [game, ...]}, in UTF-8 JSON (a leading BOM is
  tolerated); each output file is one JSON line, {"ranked": [id, ...]},
  the shortlist for that snapshot, likeliest breakout first. A snapshot
  that cannot be processed at all still gets an answer file holding an
  empty list: an empty list is a valid answer, and the right one in a
  week where nothing breaks out.

What it ranks:
  A game is a candidate when its total visits are under 25,000. The
  shortlist names the candidates most likely to reach 100,000 visits
  within the 30 days after the snapshot, at most 10 of them.

The model:
  A logistic regression fitted offline on the twelve public practice
  snapshots (2,325 eligible games, 68 breakouts). Its 33 features per
  game, in fitted order, cover: size and recent level against the daily
  rate the game still needs; the shape of its 14-day trajectory
  (overall, recent and per-half log-slopes -- the weaker half's slope
  carries the "sustained, not one spike" signal -- plus trend
  cleanliness and acceleration); spike shape (one-day share of the
  week, fading from the peak); staying power (favorites share of
  visits, average session minutes, and their interactions with
  sustained growth); launch strength (visits per day since release,
  brand-new and single-day-history flags); three trend-extrapolated
  30-day totals measured against the 100,000 bar; and the platform
  drift described below. The fitted weights are embedded as constants;
  the program is pure standard library, deterministic (probability
  ties break by game id, so reruns are byte-identical), and runs in a
  few milliseconds per snapshot.

Output policy (how many picks, and which):
  * A platform-drift statistic -- the median log-slope of daily visits
    among established (>= 25,000 visits) games -- classifies the week:
    drift above +0.012 is "viral", above -0.002 "normal", above -0.017
    "quiet", anything lower "none"; with too few established games to
    judge, the week counts as "normal". The kind caps the shortlist at
    10 / 7 / 5 / 0 picks respectively -- an empty list when the week
    looks dead, because any pick scores zero in a week with no breakout.
  * A candidate is listed only when its estimated breakout probability
    clears 0.08, however much room the cap leaves.
  * Games older than 90 days are never picked: in all practice data, no
    game that old ever broke out.
"""

import json
import math
import os

# --- fitted model (logistic regression, raw feature space) ---------------

INTERCEPT = -5.523731
COEFS = [
    -0.028598, 0.379816, 0.416006, -0.192625,
    -2.434175, 0.202202, 2.309176, 1.057258,
    -12.370453, -7.046751, 2.985627, -0.080983,
    33.838766, 0.115470, -0.524542, 0.135256,
    -0.175226, 0.617707, -0.271659, 44.570694,
    -4.237505, -0.053836, -0.011480, 0.137433,
    1.876255, 0.403642, -0.972335, 1.619171,
    5.978208, -1.921897, 11.040709, 1.720218,
    0.065062,
]

MAX_AGE_DAYS = 90          # older games never broke out in practice data
MIN_PROB = 0.08            # a pick must clear this estimated probability
PICK_CAPS = {"viral": 10, "normal": 7, "quiet": 5, "none": 0}
ELIGIBLE_VISITS = 25000
TARGET_VISITS = 100000.0


# --- small numeric helpers ------------------------------------------------

def _num(value, default):
    """float(value) when value is a usable number, else the default.

    A field that is present but null (or not a number at all) must not
    raise here: the caller's default stands in for it.
    """
    if value is None:
        return float(default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def lin_slope(ys):
    """Least-squares slope of ys against 0..n-1, with the fit's R^2."""
    n = len(ys)
    if n < 2:
        return 0.0, 0.0
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    num = 0.0
    den = 0.0
    for i, y in enumerate(ys):
        num += (i - mx) * (y - my)
        den += (i - mx) * (i - mx)
    if den == 0.0:
        return 0.0, 0.0
    slope = num / den
    intercept = my - slope * mx
    ss_tot = 0.0
    ss_res = 0.0
    for i, y in enumerate(ys):
        ss_tot += (y - my) * (y - my)
        ss_res += (y - (intercept + slope * i)) * (y - (intercept + slope * i))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return slope, r2


def platform_drift(games):
    """Median log-slope of daily visits among established (>= 25k) games.

    Returns None when the snapshot has too few established games to
    judge the week's kind (the sponsor's tiny example, say).
    """
    slopes = []
    for g in games:
        if g.get("visits", 0) >= ELIGIBLE_VISITS:
            logs = [math.log1p(float(v)) for v in g.get("daily_visits", [])]
            s, _ = lin_slope(logs)
            slopes.append(s)
    if len(slopes) < 10:
        return None
    slopes.sort()
    mid = len(slopes) // 2
    if len(slopes) % 2:
        return slopes[mid]
    return 0.5 * (slopes[mid - 1] + slopes[mid])


def week_kind(drift):
    if drift is None:
        return "normal"
    if drift > 0.012:
        return "viral"
    if drift > -0.002:
        return "normal"
    if drift > -0.017:
        return "quiet"
    return "none"


# --- feature extraction ----------------------------------------------------

def game_features(g, drift):
    """The 33 model features for one eligible game, in fitted order."""
    dv = [float(v) for v in g.get("daily_visits", [])]
    n = len(dv)
    visits = float(g.get("visits", 0))
    favs = _num(g.get("favorites"), 0)
    sess = _num(g.get("avg_session_min"), 0.0)
    age = float(g.get("days_since_release", 1))

    # The active segment: the days of the window the game existed in.
    span = int(min(age, n))
    seg = dv[n - span:] if span > 0 else dv[-1:]
    logs = [math.log1p(v) for v in seg]
    slope_all, r2 = lin_slope(logs)
    half = max(2, len(logs) // 2)
    slope_h1, _ = lin_slope(logs[:half])
    slope_h2, _ = lin_slope(logs[-half:])
    min_slope = min(slope_h1, slope_h2)
    slope5, _ = lin_slope([math.log1p(v) for v in dv[-5:]])

    last3 = sum(dv[-3:]) / 3.0
    last5 = sum(dv[-5:]) / 5.0
    last7 = dv[-7:]
    sum7 = sum(last7)
    trim7 = (sum7 - max(last7)) / 6.0 if sum7 > 0 else 0.0
    need = max((TARGET_VISITS - visits) / 30.0, 1.0)
    peak = max(dv) if dv else 0.0
    peak_idx = dv.index(peak) if peak > 0 else n - 1
    fav_ratio = favs / visits if visits > 0 else 0.0
    launch_rate = visits / max(min(age, 14.0), 1.0)
    cov5 = math.log((last5 + 1.0) / need)

    # Trend projections: where the fitted log-linear path lands in 30 days.
    m = len(logs)
    mean_log = sum(logs) / m
    level_last = math.exp(mean_log + slope_all * ((m - 1) - (m - 1) / 2.0)) - 1.0
    level_last = max(level_last, 0.0)

    def projected(slope_factor):
        b = slope_all * slope_factor
        if b > 0.30:
            b = 0.30
        elif b < -0.05:
            b = -0.05
        total = 0.0
        term = level_last
        growth = math.exp(b)
        for _ in range(30):
            term *= growth
            total += term
        return visits + total

    proj_full = math.log(max(projected(1.0), 1.0) / TARGET_VISITS)
    proj_damp = math.log(max(projected(0.6), 1.0) / TARGET_VISITS)
    proj_flat = math.log(max(visits + 30.0 * last3, 1.0) / TARGET_VISITS)
    total_all = sum(dv)

    return [
        math.log1p(visits),                       # size
        cov5,                                     # last-5 rate vs required rate
        math.log((last3 + 1.0) / need),           # last-3 rate vs required rate
        math.log((trim7 + 1.0) / need),           # spike-trimmed rate vs required
        slope_all,                                # overall log slope
        slope5,                                   # recent log slope
        min_slope,                                # weaker half's slope (sustained?)
        r2,                                       # trend cleanliness
        slope_all * abs(slope_all),               # signed square of slope
        (max(last7) / sum7) if sum7 > 0 else 0.0,  # one-day spike share
        (dv[-1] / peak) if peak > 0 else 0.0,     # last day vs peak (fading?)
        (n - 1 - peak_idx) / max(n - 1, 1),       # how long ago the peak was
        fav_ratio,                                # favorites share of visits
        sess,                                     # average session minutes
        min_slope * fav_ratio * 20.0,             # sustained growth x favorites
        min_slope * sess,                         # sustained growth x session
        math.log1p(launch_rate),                  # visits per day since release
        1.0 if age <= 7 else 0.0,                 # brand-new launch
        math.log(age),                            # age
        drift,                                    # platform drift (week kind)
        slope_all - drift,                        # growth above the platform
        proj_full,                                # trend projection vs the bar
        proj_damp,                                # damped projection vs the bar
        proj_flat,                                # no-growth projection vs the bar
        min_slope * cov5,                         # sustained growth x coverage
        (sum(dv[-3:]) / total_all) if total_all > 0 else 0.0,  # momentum share
        sess * fav_ratio,                         # session x favorites share
        len(seg) / 14.0,                          # history length in window
        1.0 if len(seg) <= 1 else 0.0,            # single-day history
        slope_h2 - slope_h1,                      # acceleration
        slope_all * len(seg) / 14.0,              # slope, discounted if history short
        proj_damp * r2,                           # projection of a clean trend
        proj_damp * fav_ratio * 10.0,             # projection x favorites share
    ]


def breakout_probability(features):
    z = INTERCEPT
    for c, f in zip(COEFS, features):
        z += c * f
    if z > 30.0:
        z = 30.0
    elif z < -30.0:
        z = -30.0
    return 1.0 / (1.0 + math.exp(-z))


# --- ranking ----------------------------------------------------------------

def normalize_game(g):
    """A copy of a raw game record with its optional fields defaulted.

    The snapshot format promises favorites, avg_session_min and creator,
    but a missing or null one must not cost the whole snapshot: the two
    numbers fall back to 0 and creator to an empty string. Required
    fields (visits, daily_visits, days_since_release) pass through as
    they are.
    """
    g = dict(g)
    g["favorites"] = _num(g.get("favorites"), 0)
    g["avg_session_min"] = _num(g.get("avg_session_min"), 0.0)
    creator = g.get("creator")
    g["creator"] = creator if isinstance(creator, str) else ""
    return g


def rank_snapshot(snapshot):
    games = [normalize_game(g) for g in snapshot.get("games", [])]
    drift = platform_drift(games)
    kind = week_kind(drift)
    cap = PICK_CAPS[kind]
    if cap == 0:
        return []
    drift_val = drift if drift is not None else 0.0
    scored = []
    for g in games:
        if g.get("visits", 0) >= ELIGIBLE_VISITS:
            continue
        if float(g.get("days_since_release", 1)) > MAX_AGE_DAYS:
            continue
        p = breakout_probability(game_features(g, drift_val))
        scored.append((p, str(g.get("id"))))
    # Highest probability first; id order breaks ties so the two grading
    # runs write byte-identical answers.
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for p, gid in scored[:cap] if p >= MIN_PROB]


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8-sig") as fh:
        snapshot = json.load(fh)
    ranked = rank_snapshot(snapshot)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        try:
            process_file(os.path.join(in_dir, name), out_path)
        except Exception:
            # Never lose a case to a crash: an empty list is a valid
            # answer (and the right one in a week with no breakouts).
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"ranked": []}) + "\n")


if __name__ == "__main__":
    main()
