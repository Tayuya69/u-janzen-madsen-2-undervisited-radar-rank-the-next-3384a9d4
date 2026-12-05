"""Undervisited Radar: rank games likeliest to pass 100k visits in 30 days.

Model: one linear score over 44 engineered features. The weights blend an
L2 logistic regression (breakout yes/no) with an L2 ridge regression on
log1p(2 * next-30-days visits / visits needed to reach 100k), both fitted
on the 12 public practice snapshots with each snapshot weighted equally.
Two hand-set stumps adjust the score: a small bonus for a steady older
grower with strong favorites, and a penalty for a faded one-day spike.

Week kind comes from platform drift: the median ratio of last-7-day to
first-7-day daily visits among established games (>=25k visits). Practice
snapshots separate cleanly (none ~0.85, quiet ~0.94, normal ~1.01,
viral ~1.22), so drift picks the list length: empty below 0.895, then
3 / 5 / 10 picks for quiet / normal / viral weeks.
"""

import bisect
import json
import math
import os
import statistics

# Blended linear weights, in the feature order built by features() below.
WEIGHTS = [
    -0.2301, 0.2856, 0.3280, 0.1213, 0.0422, 0.3279, 0.1524, -0.3855, -1.5191, -0.3224, 0.2954,
    -0.8839, -0.3871, -0.3241, -0.0036, -0.0194, -0.2002, 0.0066, -0.1199, 0.5317, 0.2387, 1.6254,
    -0.0653, -0.0136, 0.5059, 0.2944, 0.1365, -0.0341, 0.3071, 0.0478, -0.1020, 0.1243, 0.1454,
    0.4601, -0.0877, -0.3152, -0.4144, -0.8225, -0.3468, 0.9289, 0.0061, 0.0781, -0.2543, 1.2029,
]


def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def clean(daily):
    """Cut one-day spikes: a day over 3.6x the prior median is capped."""
    out = []
    for v in daily:
        prior = [x for x in out[-7:] if x > 0]
        if len(prior) >= 2:
            med = statistics.median(prior)
            if med > 0 and v > 3.6 * med:
                v = 2.0 * med
        out.append(float(v))
    return out


def slope_log(d, start=0, end=None):
    """Recency-weighted slope of log daily visits over d[start:end]."""
    end = len(d) if end is None else end
    pts = [(i, math.log1p(d[i])) for i in range(start, end) if d[i] > 0]
    if len(pts) < 2:
        return 0.0
    ws = [0.82 ** (13 - i) for i, _ in pts]
    sw = sum(ws)
    mx = sum(w * i for w, (i, _) in zip(ws, pts)) / sw
    my = sum(w * y for w, (_, y) in zip(ws, pts)) / sw
    den = sum(w * (i - mx) ** 2 for w, (i, _) in zip(ws, pts))
    if den <= 0:
        return 0.0
    return sum(w * (i - mx) * (y - my) for w, (i, y) in zip(ws, pts)) / den


def drift_of(games):
    """Median last-7 / first-7 daily-visits ratio for established games."""
    ratios = []
    for g in games:
        if g["visits"] >= 25000 and len(g["daily_visits"]) >= 14:
            d = g["daily_visits"]
            first = sum(d[:7]) / 7.0
            if first > 20:
                ratios.append((sum(d[7:]) / 7.0) / first)
    return statistics.median(ratios) if ratios else 1.0


def project(level, growth, tau):
    """30-day visits if daily growth decays exponentially with scale tau."""
    total, cum = 0.0, 0.0
    for t in range(1, 31):
        cum += growth * math.exp(-t / tau)
        total += level * math.exp(clip(cum, -3.0, 4.0))
    return total


def features(g, drift):
    """44 features for one eligible game; last two are rank percentiles,
    filled in by the caller. Also returns (log proj/need, log m3/req)."""
    d = clean(g["daily_visits"])
    while len(d) < 14:
        d = [0.0] + d
    d = d[-14:]
    visits = float(g["visits"])
    fav = g["favorites"] / max(1.0, visits)
    sess = float(g["avg_session_min"])
    age = float(g["days_since_release"])
    need = max(1.0, 100000.0 - visits)
    req = need / 30.0
    last = d[-1]
    m3 = sum(d[-3:]) / 3.0
    m7 = sum(d[-7:]) / 7.0
    prev4 = sum(d[-7:-3]) / 4.0
    first7 = sum(d[:7]) / 7.0
    nz = [x for x in d if x > 0]
    launch_mean = sum(nz) / len(nz) if nz else 0.0
    peak = max(d) if d else 0.0
    sl = slope_log(d)
    sl7 = slope_log(d, 7)
    sl_early = slope_log(d, 0, 10)
    sl_first = slope_log(d, 0, 7)
    # Staying power, noisily shown by favorites share and session length.
    stay = clip((fav - 0.02) * 8.0, -0.5, 1.5) + clip((sess - 6.0) / 8.0, -0.5, 1.0)
    level = 0.2 * d[-3] + 0.3 * d[-2] + 0.5 * d[-1]
    tau = clip(6.0 + 10.0 * max(0.0, stay), 4.0, 30.0)
    proj = project(level, clip(sl, -0.25, 0.35), tau)
    proj_long = project(level, clip(sl, -0.2, 0.22), clip(tau * 1.8, 6.0, 45.0))
    proj_flat = 30.0 * m3
    var7 = sum((x - m7) ** 2 for x in d[-7:]) / 7.0
    cv7 = (math.sqrt(var7) / m7) if m7 > 0 else 2.0
    young = 1.0 if age <= 14 else 0.0
    lr3 = clip(math.log((m3 + 1) / req), -6, 3)
    lproj = clip(math.log((proj + 1) / need), -6, 3)
    sl5 = clip(sl * 5.0, -2, 2)
    blocks = [sum(d[i:i + 3]) / 3.0 for i in (2, 5, 8, 11)]
    block_ups = sum(1 for i in range(1, 4) if blocks[i] > blocks[i - 1]) / 3.0
    fav_clip = clip(fav * 10.0, 0, 2)
    feats = [
        visits / 25000.0,
        fav_clip,
        clip(math.log(fav + 0.001), -7, 0),
        sess / 10.0,
        stay,
        math.log1p(age) / 5.0,
        1.0 if age <= 5 else 0.0,
        1.0 if age > 90 else 0.0,
        math.log1p(m3) / 8.0,
        clip(math.log((m7 + 1) / req), -6, 3),
        clip(math.log((last + 1) / req), -6, 3),
        sl5,
        clip(sl7 * 5.0, -2, 2),
        clip((sl7 - sl_early) * 5.0, -2, 2),
        clip(math.log((m3 + 1) / (prev4 + 1)), -3, 3),
        clip(math.log((m7 + 1) / (first7 + 1)), -3, 3),
        lproj,
        clip(math.log((proj_flat + 1) / need), -6, 3),
        clip(cv7, 0, 2),
        clip((min(d[-3:]) + 1) / (m3 + 1), 0, 1.5),
        clip(last / (peak + 1), 0, 1.2),
        drift * sl5,
        stay * sl5,
        stay * lproj,
        clip(min(sl_first, sl7) * 5.0, -2, 2),
        clip(math.log((proj_long + 1) / need), -6, 3),
        sl5 * lr3,
        fav_clip * sess / 10.0,
        clip(math.log((launch_mean + 1) / req), -6, 3),
        block_ups,
        (1.0 if age == 1 else 0.0) * lr3,
        (1.0 if 2 <= age <= 4 else 0.0) * lr3,
        (1.0 if 5 <= age <= 14 else 0.0) * lr3,
        (1.0 if age > 14 else 0.0) * sl5,
        (drift - 1.0) * lr3 * 3.0,
        (drift - 1.0) * young * lr3 * 3.0,
        clip((g["favorites"] + 20.0) / (visits + 400.0) * 10.0, 0, 2),
        max(0.0, lr3 + 1.0),
        max(0.0, sl5),
        max(0.0, lproj + 1.0),
        young * stay,
        (1.0 if age > 14 else 0.0) * lr3,
        0.0,  # percentile of lproj within the snapshot
        0.0,  # percentile of lr3 within the snapshot
    ]
    return feats, lproj, lr3


def stump(g):
    """Hand-set adjustments on the raw daily counts."""
    daily = g["daily_visits"]
    if not daily:
        return 0.0
    fav = g["favorites"] / max(1.0, float(g["visits"]))
    bonus = 0.0
    if (g["days_since_release"] > 14 and daily[-1] > 2.2 * max(1, daily[0])
            and fav > 0.05):
        bonus += 0.175  # steady older grower people keep favoriting
    med = sorted(daily)[len(daily) // 2]
    if max(daily) > 3.6 * max(1, med) and daily[-1] < 0.45 * max(daily):
        bonus -= 0.8  # one-day spike that already faded
    return bonus


def pick_count(drift):
    if drift < 0.895:
        return 0
    if drift < 0.985:
        return 3
    if drift < 1.11:
        return 5
    return 10


def ranked(games):
    drift = drift_of(games)
    count = pick_count(drift)
    eligible = [g for g in games if g["visits"] < 25000]
    if count == 0 or not eligible:
        return []
    rows = []
    for g in eligible:
        feats, lproj, lr3 = features(g, drift)
        rows.append([g["id"], feats, lproj, lr3, stump(g)])
    for col, key in ((42, 2), (43, 3)):
        vals = sorted(row[key] for row in rows)
        for row in rows:
            row[1][col] = bisect.bisect_left(vals, row[key]) / max(1, len(vals) - 1)
    scored = []
    for gid, feats, _lproj, _lr3, bonus in rows:
        score = sum(w * x for w, x in zip(WEIGHTS, feats)) + bonus
        scored.append((-score, gid))
    scored.sort()
    return [gid for _neg, gid in scored[:count]]


def main():
    # The grader mounts one case at /input/<id>.in and reads /output/<id>.out.
    in_dir = "/input"
    out_dir = "/output"
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        with open(os.path.join(in_dir, name), encoding="utf-8") as fh:
            snapshot = json.load(fh)
        answer = {"ranked": ranked(snapshot["games"])}
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(answer) + "\n")


if __name__ == "__main__":
    main()
