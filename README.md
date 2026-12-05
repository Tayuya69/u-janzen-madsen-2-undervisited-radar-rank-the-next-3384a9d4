# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Tayuya69/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Tayuya69/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty
[u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4):
given a snapshot of small games, rank the ones under 25,000 visits that are
likeliest to pass 100,000 visits within the next 30 days.

## How it works

`main.py` reads the snapshot from `/input/<id>.in` and writes
`{"ranked": [...]}` to `/output/<id>.out`.

- One-day spikes are cut (a day over 3.6x the prior median is capped) so a
  spike that already faded does not project forward.
- Each eligible game gets 44 engineered features: level versus the daily
  rate required to reach 100k, recency-weighted log-slope of daily visits,
  an exponential 30-day projection whose growth decays at a rate scaled by
  staying power (favorites share and session length), young-launch age-band
  interactions, within-snapshot rank percentiles, and platform-drift
  interactions.
- The score is one linear model blending an L2 logistic regression
  (breakout yes/no) with an L2 ridge regression on the log ratio of
  next-30-days visits to visits needed, both fitted on the 12 public
  practice snapshots. Two hand-set stumps add a small bonus for a steady
  older grower and a penalty for a faded spike.
- Week kind is inferred from platform drift (median last-7 / first-7 daily
  visits among established games): below 0.895 the answer is an empty list,
  otherwise 3, 5, or 10 picks for quiet, normal, or viral weeks.

On the 13 public examples it scores 1.0 on the brief's example, a mean of
0.654 on the nine breakout practice weeks, and the correct empty list on
all three no-breakout weeks. Leave-one-snapshot-out validation on the
practice set gives a breakout-week mean of 0.630.

## License

MIT. See [LICENSE](LICENSE).
