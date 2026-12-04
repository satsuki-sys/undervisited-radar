[![bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/satsuki-sys/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/satsuki-sys/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
Referral: 27qytqes

# Undervisited Radar

A forecaster that reads one snapshot of Roblox game records and ranks the
small games (under 25,000 visits) most likely to pass 100,000 visits within
the next 30 days.

## How it works

`main.py` (Python 3, standard library only, deterministic) scores every
eligible game with a logistic model fitted on the kit's 12 public practice
snapshots and their known outcomes. The features describe each game's growth
shape: the log-linear slope and curvature of its 14 daily visit counts, its
recent level against its earlier level, whether a spike already faded, the
share of visits that became favorites, session length, age, and how steadily
its daily counts climb.

The week kind is read from the platform itself: the median log change of
daily visits across all games. In a viral week the platform drifts up and
the list runs to 10 picks; in a normal week 6; in a quiet week 3, since
extra wrong picks dilute the score when only a couple of games break out.
When the drift is strongly negative (near -0.22 in the practice weeks where
nothing broke out, against about -0.1 in quiet weeks), the program answers
with an empty list — the only answer that passes a no-breakout week.

## Local results (kit checker, bar 0.4)

| case | score | case | score |
| ---- | ----- | ---- | ----- |
| ex1  | 1.000 | p07  | 0.577 |
| p01  | 0.000 | p08  | 0.775 |
| p02  | 0.531 | p09  | 0.575 |
| p03  | 0.704 | p10  | 1.000 |
| p04  | 0.308 | p11  | 1.000 |
| p05  | 0.420 | p12  | 1.000 |
| p06  | 0.417 |      |       |

11 of 13 pass: 84 of 100 dev points. Two runs write identical bytes, and
each case runs in about 0.06 s, well inside the 2 s cap.
