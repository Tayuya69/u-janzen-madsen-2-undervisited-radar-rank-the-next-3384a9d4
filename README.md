# Undervisited Radar — Rank the Next Breakout

[![make.fun rank](https://make.fun/badge/Tayuya69/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun reward](https://make.fun/badge/Tayuya69/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun entry](https://make.fun/badge/Tayuya69/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/entry.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the [make.fun bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4):
given a snapshot of small games, rank the eligible ones (under 25,000 visits)
most likely to pass 100,000 visits within 30 days.

`main.py` reads the snapshot from `/input/<id>.in` and writes
`{"ranked": [...]}` to `/output/<id>.out`. It is a logistic model fitted on
the 12 public practice snapshots over spike-robust features: daily visits are
winsorised against their own trailing median so a one-day spike cannot
masquerade as growth, then level, log-slope, growth ratios, favorites share
and session length (staying power), age, and the platform-wide drift of
established games are combined. The drift drives the empty-list call on
falling-platform weeks, and the pick count follows the model's probability
mass. Deterministic, no network, runs in well under the 2-second cap.
