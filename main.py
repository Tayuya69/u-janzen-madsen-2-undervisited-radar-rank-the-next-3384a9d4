#!/usr/bin/env python3
"""Undervisited Radar: rank eligible games by breakout probability.

A logistic model fitted on the 12 public practice snapshots. Features are
spike-robust: daily visits are winsorised against their own trailing median
so a one-day spike cannot masquerade as growth, then level, log-slope,
growth ratios, favorites share and session length (staying power), age and
the platform-wide drift of established games feed the model. The drift also
drives the empty-list call (a strongly falling platform breaks nothing out)
and the pick count follows the model's total probability mass.
"""
import json
import math
import os
import sys

# Fitted on the practice snapshots (standardised-feature logistic weights).
W = [0.4526, 0.2932, 0.9236, -0.7764, 0.1352, 0.4984, 0.0289, 0.4418,
     -0.7603, 0.8398, 0.4995, 0.214, 0.0414, -0.0916, -0.1946, -0.6997,
     0.5239, -0.8854, 0.3318, 0.0006, -0.9542, 1.3635, 1.1828, 0.5963,
     -0.0211, -0.3649, 0.3095, -1.0173, 0.6726, 0.3361, 0.6452, 0.2369]
B = -3.3609
MU = [4.5104, -3.5354, 0.1311, 0.3144, 0.3719, 0.6284, 0.5247, 2.4599,
      3.5728, 0.1273, 1.0821, 0.2216, 8.0594, 0.1676, 1.4065, 0.1961,
      -3.2909, 0.6088, 0.0662, 0.3072, 0.787, 0.1418, 0.8523, 0.2482,
      0.0233, 0.1934, 0.0109, 0.0746, 0.3427, 0.9862, 4.9467, 0.1132]
SD = [1.6684, 1.7001, 0.8352, 0.755, 1.0401, 1.1658, 0.2985, 0.6201,
      1.5817, 0.3333, 0.4394, 0.587, 1.3163, 0.6051, 1.0014, 0.1224,
      1.9508, 1.809, 0.206, 0.8353, 1.9658, 0.3633, 0.2877, 0.8609,
      0.2075, 1.0471, 0.1331, 0.5008, 2.1005, 2.843, 1.4508, 0.3561]


def med(v):
    v = sorted(v)
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def features(g, drift):
    d = [float(x) for x in g["daily_visits"]]
    d = [0.0] * (14 - len(d)) + d[-14:]
    age = max(int(g.get("days_since_release", 14)), 1)
    nz = [(i, v) for i, v in enumerate(d) if v > 0]
    prior = [v for i, v in nz if i < 11]
    pmed = med(prior) if prior else 0.0
    spike = math.log((max(d[-3:]) + 10) / (pmed + 10)) if age > 4 else 0.0
    # Winsorise: cap each day at 4x the median of its own past.
    w = []
    for i, v in enumerate(d):
        prev = [x for x in d[:i] if x > 0]
        cap = 4 * med(prev) + 50 if len(prev) >= 3 else 1e18
        w.append(min(v, cap))
    base = med(w[-3:])
    rawbase = med(d[-3:])
    pts = [(i, math.log(v + 1)) for i, v in enumerate(w) if v > 0][-12:]
    if len(pts) >= 3:
        sw = sum(0.88 ** (13 - x) for x, _ in pts)
        mx = sum(0.88 ** (13 - x) * x for x, _ in pts) / sw
        my = sum(0.88 ** (13 - x) * y for x, y in pts) / sw
        den = sum(0.88 ** (13 - x) * (x - mx) ** 2 for x, _ in pts)
        slope = sum(0.88 ** (13 - x) * (x - mx) * (y - my)
                    for x, y in pts) / max(den, 1e-9)
        resid = math.sqrt(sum(0.88 ** (13 - x) *
                              (y - (my + slope * (x - mx))) ** 2
                              for x, y in pts) / sw)
    else:
        slope, resid = 0.0, 0.3
    r3 = sum(w[-3:]) / 3
    p3 = sum(w[-6:-3]) / 3
    r7 = sum(w[-7:]) / 7
    p7 = sum(w[-14:-7]) / 7
    visits = max(int(g["visits"]), 1)
    fav = g.get("favorites", 0) / visits
    sess = float(g.get("avg_session_min", 10) or 10)
    need = (100000 - visits) / 30
    ld = math.log(max(drift, 0.5))
    gr = min(max(slope, -0.03), 0.14)
    proj = 0.0
    lvl = max(base, 1.0)
    for t in range(30):
        lvl *= math.exp(gr * math.exp(-t / 20))
        proj += lvl
    young = 1.0 if age <= 4 else 0.0
    newborn = 1.0 if age <= 2 else 0.0
    return [
        math.log(max(base, 1)), math.log(max(base, 1) / max(need, 1)),
        slope * 10, spike, math.log((r3 + 10) / (p3 + 10)),
        math.log((r7 + 10) / (p7 + 10)), fav * 10,
        math.log(max(sess, 1)), math.log(age), young,
        min(d[-1] / max(rawbase, 1), 3), ld * 3, math.log(visits),
        slope * 10 * ld * 3, fav * 10 * math.log(max(sess, 1)), resid,
        math.log(proj / max(100000 - visits, 1)),
        young * math.log(max(rawbase, 1)), young * fav * 10,
        young * math.log(max(sess, 1)), spike * math.log(max(sess, 1)),
        min(spike, 2) * fav * 10, len(nz) / 14,
        math.log((sum(w[-2:]) / 2 + 10) / (sum(w[-5:-2]) / 3 + 10)),
        young * ld * 3, newborn * math.log(max(rawbase, 1)),
        newborn * ld * 3, slope * 10 * fav * 10,
        slope * 10 * math.log(max(sess, 1)), math.log(max(base, 1)) * ld * 3,
        math.log(max(g.get("favorites", 0), 1)), fav * 10 * ld * 3,
    ]


def platform_drift(games):
    """Recent vs early daily visits of established (>=25k) games."""
    est = [g for g in games if g["visits"] >= 25000]
    if len(est) < 5:
        return 1.0
    early = sum(sum(g["daily_visits"][:3]) for g in est)
    late = sum(sum(g["daily_visits"][-3:]) for g in est)
    return late / max(early, 1)


def rank(snapshot):
    games = snapshot["games"]
    drift = platform_drift(games)
    if drift < 0.93:
        return []
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        x = features(g, drift)
        z = B + sum(wi * (xi - mu) / sd
                    for wi, xi, mu, sd in zip(W, x, MU, SD))
        p = 1 / (1 + math.exp(-max(min(z, 30), -30)))
        scored.append((p, g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    mass = sum(p for p, _ in scored[:15])
    n = max(3, min(10, round(mass * 0.7), len(scored)))
    return [gid for _, gid in scored[:n]]


def main():
    if len(sys.argv) >= 3:
        inp, outp = sys.argv[1], sys.argv[2]
    else:
        names = sorted(f for f in os.listdir("/input") if f.endswith(".in"))
        inp = os.path.join("/input", names[0])
        outp = os.path.join("/output", names[0][:-3] + ".out")
    with open(inp, encoding="utf-8-sig") as fh:
        snapshot = json.load(fh)
    answer = {"ranked": rank(snapshot)}
    os.makedirs(os.path.dirname(outp) or ".", exist_ok=True)
    with open(outp, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(answer) + "\n")


if __name__ == "__main__":
    main()
