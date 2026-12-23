#!/usr/bin/env python3
"""Evaluation of the day gate on the extract of UNSW-IoTraffic (PROTOCOL-3.md).

    python evaluate_days.py FOLDER_WITH_NPZ development|test

FOLDER holds the files that export_unsw.py wrote. Real botnet seconds of N-BaIoT (../../data/attacks.npz) are added to
outbound traffic to measure how often and how fast an attack is found.
"""
import json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_unsw as U
import day_gate as G

DAY = G.DAY
HALF = json.load(open(os.path.join(HERE, "..", "..", "data", "split.json")))
RATES, ONSETS, ORDERS, SEED = (1, .1, .01), 4, 100, 3


class Stream:
    def __init__(s, z, d):
        s.m0, s.N = int(z["m0"]), int(z["T"]) - int(z["m0"]); s.t = z[d + "_t"].astype(np.int64) - s.m0; s.F = z[d + "_feat"].astype(float); s.z = z[d + "_score"].astype(float); s.cal = z[d + "_cal"].astype(float); s.mu, s.sd = z[d + "_mu"], z[d + "_sd"]
        off = z["observed"] - s.m0; s.first = np.zeros(s.N, bool); s.first[off[(off > 0) & (off < s.N)]] = True; s.first[0] = True
        s.th, s.q = U.threshold(s.cal, 20), U.bound(len(s.cal), 20); s.e = U.factors(s.q); s.t99 = np.quantile(s.cal, .99)

    def dev(s, F): return np.sqrt((((F - s.mu) / s.sd) ** 2).mean(1))
    def background(s, a, H): F = np.zeros((H, 7)); i, j = np.searchsorted(s.t, [a, a + H]); F[s.t[i:j] - a] = s.F[i:j]; return F


def seconds_rules(s, start=G.START):
    """actions of the two rules that count seconds, only on the days that the day gate monitors"""
    hit = np.zeros(s.N, bool); hit[s.t[s.z > s.th]] = True; h5 = np.zeros(s.N, bool); h5[s.t[s.z > s.t99]] = True; a, b = start * DAY, s.N // DAY * DAY
    return {n: np.array([x for x in o if a <= x < b], int) for n, o in (("gate, 20 lanes", U.gate(hit, s.first, 20, *s.e, U.A)), ("5 consecutive (1%)", U.consecutive(h5, s.first, 5)))}


def deviation_levels(s):
    """day level computed on the old deviation score: ablation of the novelty score"""
    nd = s.N // DAY; c = np.searchsorted(s.t, np.arange(nd + 1) * DAY); y = np.array([G.level(s.t[c[k]:c[k + 1]], s.z[c[k]:c[k + 1]]) for k in range(nd)]); return y, np.r_[0, np.maximum.accumulate(y)] if nd else y, c


def frozen(o, start=G.START):
    """ablation: known days and level fixed after the first `start` days"""
    if o.nd <= start: return []
    tr = G.cKDTree(o.P[o.known[start]]); L = o.lev[start]; r = []
    for k in range(start, o.nd):
        if len(o.t[k]):
            e, v = G.runs(o.t[k], tr.query(o.P[o.c[k]])[0] * o.grid); e = e[v > L]
            if len(e): r.append((k, o._blocked(e), o._breaks(e)))
    return r


def main(src, half):
    files = {f[:-4].split("_")[0]: np.load(os.path.join(src, f)) for f in sorted(os.listdir(src)) if f.endswith(".npz")}; S = {(n, d): Stream(z, d) for n, z in files.items() if n in HALF[half] for d in ("out", "in") if d + "_t" in z}
    R, P, Q, D = evaluate(S)
    for x, f in ((R, "false"), (P, "power"), (Q, "orders"), (D, "days")): x.to_csv(f"table_days_{half}_{f}.csv", index=False)
    summary(R, P, Q, half)


def evaluate(S, seed=SEED):
    att = np.load(os.path.join(HERE, "..", "..", "data", "attacks.npz")); rg = np.random.default_rng(seed); rows, pw, perm, days = [], [], [], []
    for (n, d), s in S.items():
        o = G.DayGate(s.t, s.F, s.N); M = o.monitored; bound = sum(1 / (k + 1) for k in range(G.START, o.nd)); add = lambda r, nd, na, bl: rows.append((n, d, r, M, nd, na, bl, bound))        # na: interruptions, that is separate blocks of 600 s
        add("day gate", len(o.acts), sum(a[5] for a in o.acts), sum(a[2] for a in o.acts)); f = frozen(o); add("day gate, frozen after 9 days", len(f), sum(x[2] for x in f), sum(x[1] for x in f)); days += [(n, d, *a) for a in o.acts]
        y, L, c = deviation_levels(s); A = [k for k in range(G.START, o.nd) if y[k] > L[k]]; bl = br = 0
        for k in A: e, v = G.runs(s.t[c[k]:c[k + 1]], s.z[c[k]:c[k + 1]]); e = e[v > L[k]]; bl += o._blocked(e); br += o._breaks(e)
        add("day level, deviation score", len(A), br, bl)
        for r, x in seconds_rules(s).items(): add(r, len(np.unique(x // DAY)), o._breaks(x) if len(x) else 0, U.blocked(list(x), s.N) if len(x) else 0)
        if not M: continue
        for _ in range(ORDERS): p = G.DayGate(s.t, s.F, s.N, order=rg.choice(o.nd, G.START + 1, replace=False)); perm.append((n, d, len(p.acts)))
        if d == "in": continue
        for key in att.files:
            dev, kind = key.split("|"); q = att[key]; H = len(q)
            for _ in range(ONSETS):
                k = int(rg.integers(G.START, o.nd)); a = int(rg.integers(k * DAY, (k + 1) * DAY - H)); B = s.background(a, H)
                for rate in RATES:
                    w = q.copy()
                    if rate < 1: m = rg.binomial(q[:, 0].astype(int), rate); w[:, 1] = np.where(q[:, 0] > 0, q[:, 1] / np.maximum(q[:, 0], 1) * m, 0); w[:, 0] = m; w[:, 3] = q[:, 3] / rate * (m > 1)
                    F = G.add_attack(B, w); x = s.dev(F); f0 = np.r_[True, np.zeros(H - 1, bool)]; g = U.gate(x > s.th, f0, 20, *s.e, U.A); c5 = U.consecutive(x > s.t99, f0, 5); e, v = G.runs(np.arange(H), x); e = e[v > L[k]]
                    pw.append((n, dev, kind, rate, o.first(F, k), e[0] + 1 if len(e) else np.inf, g[0] + 1 if g else np.inf, c5[0] + 1 if c5 else np.inf))
    R = pd.DataFrame(rows, columns="device direction rule days action_days interruptions blocked_s bound".split()); P = pd.DataFrame(pw, columns=["device", "source", "attack", "rate", "day gate", "day level, deviation score", "gate, 20 lanes", "5 consecutive (1%)"]); Q = pd.DataFrame(perm, columns="device direction action".split()); D = pd.DataFrame(days, columns="device direction day second blocked_s level_today level_before interruptions".split())
    return R, P, Q, D


def summary(R, P, Q, half):
    rg = np.random.default_rng(1); T = R[R.days > 0]; print(f"{half}: {T.device.nunique()} devices, {T.groupby(['device', 'direction']).ngroups} streams, {T[T.rule == 'day gate'].days.sum()} monitored stream-days, bound {T[T.rule == 'day gate'].bound.sum():.1f} action-days")
    for r, g in T.groupby("rule", sort=False):
        v = g.groupby("device")[["days", "action_days", "interruptions", "blocked_s"]].sum().values.astype(float); b = v[rg.integers(0, len(v), (4000, len(v)))].sum(1); b = b[:, 1] / b[:, 0]; t = v.sum(0)
        print(f"  {r:30} action-days {t[1]:6.0f} = {t[1] / t[0]:.4f}/day [{np.quantile(b, .025):.4f}, {np.quantile(b, .975):.4f}]  interruptions {t[2]:6.0f}  blocked {t[3] / t[0]:8.1f} s/day  streams with none {int((g.action_days == 0).sum())}/{len(g)}  worst stream {(g.action_days / g.days).max():.3f}")
    print(f"  random order of the days: action on day {G.START + 1} in {Q.action.mean():.4f} of {len(Q)} orders (bound {1 / (G.START + 1):.4f}); largest stream {Q.groupby(['device', 'direction']).action.mean().max():.3f}")
    for rate, g in P.groupby("rate", sort=False):
        for c in P.columns[4:]:
            x = g[c].values; f = np.isfinite(x); m = pd.Series(f).groupby(g.device.values).mean(); print(f"  rate x{rate:<5} {c:30} found {100 * f.mean():5.1f} %  median {np.median(x[f]) if f.any() else np.nan:5.0f} s  p95 {np.quantile(x[f], .95) if f.any() else np.nan:5.0f} s  worst device {100 * m.min():5.1f} % ({m.idxmin()})")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[2] not in ("development", "test"): sys.exit(__doc__)
    main(*sys.argv[1:])
