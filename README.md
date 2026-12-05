# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/bailinlong1-collab/roblox-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/bailinlong1-collab/roblox-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An offline program that reads one snapshot of Roblox game records and
writes a ranked shortlist of at most 10 game ids: the games under 25,000
total visits it judges most likely to pass 100,000 visits within the 30
days after the snapshot.

## How it runs

`main.py` (Python, standard library only) is the whole entry. For every
`<id>.in` in the input directory it writes `<id>.out` holding
`{"ranked": [...]}` in the output directory. The directories come from
`MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` when set, and default to
`/input` and `/output`. The program is deterministic (probability ties
break by game id), needs no network, and takes a few milliseconds per
snapshot — far inside the 2-second per-case cap.

## The model

A logistic regression fitted offline on the twelve public practice
snapshots — 2,325 eligible games, 68 of which broke out. The fitted
weights are embedded in `main.py` as constants; nothing is trained or
fetched at run time.

Each eligible game is described by 33 features in a few groups:

- **Level vs. the bar.** Mean daily visits over the last 3 and 5 days
  and a spike-trimmed weekly mean, each as a log-ratio against the daily
  rate the game needs — `(100,000 − visits) / 30`.
- **Trajectory.** The log-linear slope of daily visits over the active
  window, over the last 5 days, and over each half of the window. The
  *minimum* of the two half-slopes — growth that is sustained in both
  halves, not one spike — is the strongest single signal, together with
  the trend's R², a signed squared-slope term that discounts freak
  one-day wonders, acceleration, and the slope discounted by how much
  history the game actually has.
- **Projections.** The fitted trend is extrapolated 30 days out (full
  slope, damped slope, and flat) and compared against the 100,000 bar,
  including interactions with trend cleanliness and favorites share.
- **Spike resistance.** The largest day's share of the last week, the
  last day's level relative to the peak, and how long ago the peak was.
- **Staying power.** Favorites as a share of visits, average session
  minutes, and their interactions with sustained growth.
- **Launch strength and age.** Visits per day since release, a
  brand-new-launch flag, single-day-history flag, log age, and the
  share of all visits that arrived in the last 3 days.
- **Platform drift.** The median log-slope of established (≥ 25k visit)
  games in the same snapshot, and the game's slope above that drift.

Two hard rules sit outside the regression, both read off the practice
data:

- **Age filter.** No eligible game older than 90 days broke out in any
  of the twelve practice snapshots (0 of 744 such games), so older
  games are never picked.
- **Week-kind output policy.** The platform drift separates the four
  kinds of week cleanly (viral > +0.012, normal > −0.002, quiet >
  −0.017, otherwise a no-breakout week). The pick cap follows the kind —
  viral 10, normal 7, quiet 5 — and a no-breakout week gets an **empty
  list**, the only answer that scores there. Every pick must also clear
  an estimated breakout probability of 0.08. If a snapshot has too few
  established games to judge the drift (the sponsor's two-game example),
  the week is treated as normal.

## Validation on the practice snapshots

Scored with the competition's official formula and checker. "Shipped"
is the program in this repository (fitted on all twelve snapshots);
"LOSO" refits the same pipeline with each snapshot held out, the honest
generalization estimate. The pass bar for practice snapshots is 0.4.

| Case | Kind   | Breakouts | Shipped | LOSO |
|------|--------|-----------|---------|------|
| ex1  | —      | 1         | 1.000   | —    |
| p01  | quiet  | 2         | 0.146   | 0.13 |
| p02  | quiet  | 2         | 0.345   | 0.21 |
| p03  | quiet  | 3         | 0.765   | 0.77 |
| p04  | normal | 5         | 0.531   | 0.50 |
| p05  | normal | 4         | 0.555   | 0.57 |
| p06  | normal | 7         | 0.500   | 0.50 |
| p07  | viral  | 15        | 0.621   | 0.62 |
| p08  | viral  | 14        | 0.936   | 0.93 |
| p09  | viral  | 16        | 0.824   | 0.75 |
| p10  | none   | 0         | 1.000   | 1.00 |
| p11  | none   | 0         | 1.000   | 1.00 |
| p12  | none   | 0         | 1.000   | 1.00 |

Mean score over the twelve practice snapshots: **0.685 shipped, 0.665
LOSO**, with **10 of 12 at or above the 0.4 bar** in both. The two
misses are quiet weeks whose breakouts include games that sat flat at
the snapshot and only started rising inside the following 30 days —
movement nothing in the snapshot shows. The three no-breakout weeks are
answered with empty lists and score 1.0 each.

## Layout

- `main.py` — the entry: features, fitted weights, week-kind policy, I/O.
- `LICENSE` — MIT.
- `.makefun/owner.json` — the entrant wallet claim file.
