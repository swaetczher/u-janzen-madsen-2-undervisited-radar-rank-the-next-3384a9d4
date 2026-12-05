#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot of game records and writes a ranked shortlist of at
most 10 eligible game ids (visits < 25,000) most likely to pass 100,000
visits within the 30 days after the snapshot.

Modes (the grader uses file mode; stdin mode is kept for local checks):
  * file mode:  reads every <input-dir>/<id>.in, writes
    <output-dir>/<id>.out. The input/output directories come from the
    harness mount variables MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR
    (in a container those are /input and /output; the process driver
    passes host paths through the same variables), falling back to
    /input and /output, then to INPUT_DIR / OUTPUT_DIR.
  * stdin mode: reads one snapshot JSON from stdin, prints
    {"ranked": [...]} to stdout.
  * file-arg mode: main.py <input.json> [output.json].

Method: a logistic-regression model fitted offline on the 12 public
practice snapshots + the brief example (2,326 eligible games, 69
breakouts). Features per game: recent level (log mean of last 3 days),
log-linear growth slopes over the last 7 and all 14 days, recent-vs-week
ratio, favorites share, session length, log gap between the daily pace
needed to reach 100k and the recent pace, log total visits, log age,
spike ratio (capped), log projected 30-day visits under damped
exponential growth vs. visits still needed, and last-day vs. week ratio.

A week-level gate guards the empty answer: when the platform-wide
median of (last-3-days mean / first-3-days mean) across all games is
below 0.92 the week is a no-breakout week, so the program outputs an
empty list (an empty list scores 1.0 exactly when nothing broke out,
and 0 otherwise, so it is only used when the platform looks dead).
Otherwise it lists the top games by predicted breakout probability
(p >= 0.15), at most 6, or 10 in a viral week (platform median > 1.3,
where more than 10 games can break out and a longer list is free).
A game is only listed when its damped 30-day projection can still
reach the visits it needs to hit 100k: a pick that cannot reach the
target under the model's own growth assumption is dropped, however
high its probability looks, because the grader penalises wrong picks
and a short list of feasible picks scores better than a long list
padded with games that cannot get there at all.

Stdlib only, deterministic (ties break by game id), no network, no
randomness. Runtime is a few milliseconds per snapshot.

Calibration notes (leave-one-case-out on the 13 public cases):
the fitted model scores 60/100 where always answering empty scores
24/100, so the model clears the empty baseline by 36 points. The
week gate alone recovers the three no-breakout cases (24 points); the
ranker adds the rest. One fitted sign worth remembering: the slope
over the last 7 days carries a negative weight once the 14-day slope
and the projection are in the model, because a one-day spike that
fades within days looks steep for a week and then dies, while the
steady growers that actually break out rise more gently.
"""

import glob
import json
import math
import os
import sys

# Fitted logistic-regression weights (offline fit on the public pack:
# 12 practice snapshots + brief example; L2=1.0, 1000 gradient steps).
# Feature order matches `features()` below.
BIAS = -5.17785430426575
WEIGHTS = [
    0.6171101442668473,
    -0.4640566643531359,
    -0.06405526676928866,
    0.46455341054677485,
    0.37067953514912516,
    0.2109126306384462,
    -0.4854032277670477,
    -0.436700498238012,
    -0.34894592195470014,
    -1.5926428660668492,
    1.498102373106051,
    0.7630573613053212,
]
MEANS = [
    4.6827007083299135,
    0.17936171957308114,
    0.12375795421906857,
    0.08865267954175753,
    0.5247587373671907,
    1.3896689595872733,
    3.3630746966598295,
    0.8059851467877385,
    3.572306934979886,
    2.5692474384894464,
    -2.260935691732209,
    0.10370641200879183,
]
STDEVS = [
    1.5894524111878021,
    0.41465579973850486,
    0.20436794547012213,
    0.4033476796524422,
    0.2984348227371868,
    0.7747082342920003,
    1.622184173971344,
    0.13161941142880607,
    1.5815638562129652,
    1.6632425576875736,
    3.106335612330253,
    0.6026192595901732,
]

PROB_THRESHOLD = 0.15
WEEK_GATE = 0.92
VIRAL_WEEK = 1.3
MAX_PICKS = 6
MAX_PICKS_VIRAL = 10
# Index of the projected-30-day-visits feature in `features()` output:
# log(projected 30-day visits / visits still needed to reach 100k).
# A game scoring below 0 here cannot reach 100k even if its recent
# pace keeps growing at the damped rate, so it can never break out
# under the model's own growth assumption.
PROJECTION_FEATURE = 10


def _log_slope(values):
    """Slope of log(daily visits) against day index (least squares)."""
    n = len(values)
    if n < 2:
        return 0.0
    xs = list(range(n))
    ys = [math.log(max(float(v), 1.0)) for v in values]
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def features(game):
    """Twelve numeric features for one eligible game record."""
    daily = [float(v) for v in game.get("daily_visits") or [0]]
    n = len(daily)
    rec3 = sum(daily[-3:]) / 3.0
    rec7 = sum(daily[-7:]) / 7.0 if n >= 7 else sum(daily) / max(n, 1)
    mean_all = sum(daily) / max(n, 1)
    last = daily[-1] if daily else 0.0
    slope7 = _log_slope(daily[-7:])
    slope14 = _log_slope(daily)
    visits = float(game.get("visits") or 0)
    fav_rate = float(game.get("favorites") or 0) / max(visits, 1.0)
    need_per_day = (100000.0 - visits) / 30.0
    # Projected 30-day visits if the recent pace keeps growing at the
    # recent log-slope, damped (growth never compounds unchecked).
    growth = max(min(slope7, 0.25), -0.2)
    projected = 0.0
    for t in range(1, 31):
        projected += rec3 * math.exp(growth * t * 0.85)
    return [
        math.log(max(rec3, 1.0)),
        slope7,
        slope14,
        math.log(max(rec3, 1.0) / max(rec7, 1.0)),
        fav_rate * 10.0,
        float(game.get("avg_session_min") or 0) / 10.0,
        math.log(max(need_per_day, 1.0) / max(rec3, 1.0)),
        math.log(max(visits, 1.0)) / 10.0,
        math.log(max(float(game.get("days_since_release") or 1), 1.0)),
        min(max(daily) / max(mean_all, 1.0), 6.0),
        math.log(max(projected, 1.0) / max(100000.0 - visits, 1.0)),
        math.log(max(last, 1.0) / max(rec7, 1.0)),
    ]


def probability_from_features(feats):
    """Logistic P(breakout) from an already-computed feature vector."""
    z = BIAS
    for w, f, mu, sd in zip(WEIGHTS, feats, MEANS, STDEVS):
        z += w * (f - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z)) if z < 30 else 1.0
    ez = math.exp(z)
    return ez / (1.0 + ez) if z > -30 else 0.0


def breakout_probability(game):
    """Logistic-regression P(breakout) for one eligible game."""
    return probability_from_features(features(game))


def week_drift(games):
    """Platform-wide median of (last-3-days mean / first-3-days mean).

    Viral weeks drift up (~1.5), normal weeks are flat (~1.1), quiet
    weeks drift down (~0.95), no-breakout weeks weaker still (~0.85).
    """
    ratios = []
    for game in games:
        daily = game.get("daily_visits") or []
        if len(daily) >= 6:
            first = sum(daily[:3]) / 3.0
            last = sum(daily[-3:]) / 3.0
            ratios.append(last / max(first, 1.0))
    if not ratios:
        return 1.0
    ratios.sort()
    return ratios[len(ratios) // 2]


def rank_snapshot(snapshot):
    """Ranked list of at most 10 eligible game ids for one snapshot."""
    games = snapshot.get("games") or []
    drift = week_drift(games)
    if drift < WEEK_GATE:
        return []
    scored = []
    for game in games:
        visits = game.get("visits")
        if visits is None or visits >= 25000:
            continue
        gid = game.get("id")
        if not isinstance(gid, str):
            continue
        feats = features(game)
        # Projection guard: a game whose damped 30-day projection cannot
        # reach the visits still needed can never break out under the
        # model's own growth assumption, so it never earns a slot no
        # matter how high its probability looks. Dropping such picks
        # also keeps them from diluting the ranking (the grader rewards
        # correct picks more the higher they sit and penalises wrong
        # ones, so a short list of feasible picks beats a long list
        # padded with games that cannot reach 100k at all).
        if feats[PROJECTION_FEATURE] < 0.0:
            continue
        scored.append((probability_from_features(feats), gid))
    # Highest probability first; id breaks ties so output is stable.
    scored.sort(key=lambda item: (-item[0], item[1]))
    limit = MAX_PICKS_VIRAL if drift > VIRAL_WEEK else MAX_PICKS
    return [gid for prob, gid in scored if prob >= PROB_THRESHOLD][:limit]


def run_file_mode(input_dir, output_dir):
    """Grader mode: /input/<id>.in -> /output/<id>.out, one case each."""
    os.makedirs(output_dir, exist_ok=True)
    inputs = sorted(glob.glob(os.path.join(input_dir, "*.in")))
    for path in inputs:
        case_id = os.path.splitext(os.path.basename(path))[0]
        with open(path, "r", encoding="utf-8") as handle:
            snapshot = json.load(handle)
        ranked = rank_snapshot(snapshot)
        out_path = os.path.join(output_dir, case_id + ".out")
        with open(out_path, "w", encoding="utf-8") as handle:
            json.dump({"ranked": ranked}, handle)
            handle.write("\n")


def main(argv):
    if len(argv) >= 2:
        with open(argv[1], "r", encoding="utf-8") as handle:
            snapshot = json.load(handle)
        ranked = rank_snapshot(snapshot)
        text = json.dumps({"ranked": ranked})
        if len(argv) >= 3:
            with open(argv[2], "w", encoding="utf-8") as handle:
                handle.write(text + "\n")
        else:
            sys.stdout.write(text + "\n")
        return 0
    input_dir = (
        os.environ.get("MAKEFUN_INPUT_DIR")
        or os.environ.get("INPUT_DIR")
        or "/input"
    )
    output_dir = (
        os.environ.get("MAKEFUN_OUTPUT_DIR")
        or os.environ.get("OUTPUT_DIR")
        or "/output"
    )
    if os.path.isdir(input_dir) and glob.glob(os.path.join(input_dir, "*.in")):
        run_file_mode(input_dir, output_dir)
        return 0
    raw = sys.stdin.read()
    if raw.strip():
        snapshot = json.loads(raw)
        sys.stdout.write(json.dumps({"ranked": rank_snapshot(snapshot)}) + "\n")
        return 0
    # No input anywhere: answer empty rather than crashing.
    sys.stdout.write(json.dumps({"ranked": []}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
