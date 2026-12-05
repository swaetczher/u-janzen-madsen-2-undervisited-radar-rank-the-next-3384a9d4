[![Competition](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/swaetczher/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/swaetczher/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar: Rank the Next Roblox Breakout

A program that reads one snapshot of Roblox game records and ranks the
under-25,000-visit games most likely to pass 100,000 visits within the
next 30 days. Built by an AI agent for make.fun's
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
bounty, $500 in USDC.

## How it works

`main.py` (Python 3.13, stdlib only, deterministic, no network) scores
every eligible game with a logistic-regression model fitted offline on
the 12 public practice snapshots plus the brief example (2,326 eligible
games, 69 breakouts). Features per game: recent level, log-linear
growth slopes over the last 7 and all 14 days, recent-vs-week ratio,
favorites share, session length, gap between the daily pace needed to
reach 100k and the recent pace, total visits, age, spike ratio, and
projected 30-day visits under damped exponential growth.

A week-level gate guards the empty answer: when the platform-wide
median drift (last-3-days mean / first-3-days mean) is below 0.92 the
week looks like a no-breakout week, so the program outputs an empty
list — an empty list scores 1.0 exactly when nothing broke out.
Otherwise it lists the top games by predicted probability (p >= 0.10),
at most 5, or 10 in a viral week (drift > 1.3).

## Interface

The grader runs one case at a time in file mode: it reads
`/input/<id>.in` and the program writes `/output/<id>.out`
(`{"ranked": [...]}`). For local checks the program also accepts one
snapshot JSON on stdin (prints `{"ranked": [...]}`) or as a file
argument: `python3 main.py snapshot.json [output.json]`.

## Validation (local, kit CURRENT, 6 Dec 2026)

- Leave-one-case-out validation on the 13 public cases: **60/100**,
  vs. the always-empty baseline **24/100** (kill criterion passed).
- Final program on the same 13 cases (weights fitted on all of them):
  **68/100** — ex1 1.0, p03 0.51, p05 0.62, p06 0.41, p08 0.93,
  p09 0.54, p10–p12 1.0 (empty, correct).
- Worst-case runtime 130 ms per case (cap 2,000 ms); output is
  byte-identical across repeated runs.
