# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Tayuya69/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Tayuya69/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty [Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

`main.py` reads the snapshot JSON from `/input/<id>.in` and writes a ranked
list of at most 10 eligible game ids (under 25,000 visits) to
`/output/<id>.out`: the games likeliest to pass 100,000 visits within the
next 30 days, or an empty list when the platform-wide drift says nothing
will break out.

Model: a rank-percentile ensemble (50/50) of an L2 logistic regression and
gradient-boosted depth-2 trees, fitted on the 12 public practice snapshots.
Features include spike-cut, winsorised log-trend fits, exponential 30-day
projections whose decay horizon scales with staying power (favorites share
and session length), young-launch level signals, and within-snapshot rank
percentiles. The number of picks follows the established games' drift:
empty on a collapsing week, then 3 / 5 / 10 for quiet / normal / viral weeks.
