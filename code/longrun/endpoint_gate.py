#!/usr/bin/env python3
"""Day gate with a memory of remote endpoints (PROTOCOL-8.md).

    python endpoint_gate.py DAYS ENDPOINTS HALF OUT.csv [--design]
        DAYS       folder with the day records of UNSW-IoTraffic (unsw_days_*.zip, unpacked)
        ENDPOINTS  folder with the endpoint files of second_pass.py for that half
        HALF       development or test

The gate has one or two parts, and it acts when one of them does. A part (w, r) scores a second by its novelty (day_gate_online.py), multiplied
by the weight w if no packet of that second goes to, or comes from, an endpoint group that is missing in the memory. Its level is the r-th largest
leave-one-day-out value of the commissioning days. (1, 1) is the published gate; w = 0 counts only seconds with an unknown endpoint. A group is the
remote /24 (IPv4) or /48 (IPv6) network with protocol and service port, unless stated otherwise. Both memories only grow, so a day that joins
them can only lower the score of another day, as for the published gate.
"""
import json, os, sys, zlib
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import attacks as T, day_gate_online as O
from modes_days import Full
DAY, RATES, ONSETS = 86400, (1, .1, .01), 4
LEVELS = {"address+port": "ends_full", "/24+port": "ends_p24", "/16+port": "ends_p16"}
#            name, group, commissioning days K, parts (w, r)
SETTINGS = [("published gate", "/24+port", 9, ((1, 1),)), ("with endpoints", "/24+port", 9, ((1, 1), (0, 2))),
            ("second largest value, no endpoints", "/24+port", 9, ((1, 2),)), ("unknown endpoints only", "/24+port", 9, ((0, 2),)), ("with endpoints, whole address", "address+port", 9, ((1, 1), (0, 2))), ("with endpoints, /16", "/16+port", 9, ((1, 1), (0, 2)))]
DESIGN = [(f"{g} K={K} " + " or ".join(f"w={w},r={r}" for w, r in p), g, K, p) for K in (9, 19) for g, ps in (("/24+port", (((1, 1),), ((1, 2),), ((0, 1),), ((0, 2),), ((0, 3),), ((1, 1), (0, 1)), ((1, 1), (0, 2)), ((1, 1), (0, 3)))), ("address+port", (((1, 1), (0, 2)),)), ("/16+port", (((1, 1), (0, 2)),))) for p in ps]


class Endpoints:
    """one stream, one kind of group: the groups of each day, and the seconds with packets of groups that are new or were first seen on day 9 or later"""
    def __init__(s, q, d, kind):
        key = np.c_[q[LEVELS[kind]], q["ends_proto"].astype(int), q["ends_port"].astype(int)]; g = np.unique(key, axis=0, return_inverse=True)[1].ravel(); s.n = int(g.max()) + 1; s.first = np.zeros(s.n, bool); s.first[g[q[d + "_pre"]]] = True
        c = np.r_[0, np.cumsum(q[d + "_seen_n"])]; s.seen = [np.unique(g[q[d + "_seen"][a:b]]) for a, b in zip(c, c[1:])]; r = q[d + "_day"]; assert (np.diff(r.astype(int)) >= 0).all()
        c = np.searchsorted(r, np.arange(len(s.seen) + 1)); s.rows = [(q[d + "_t"][a:b].astype(np.int64) + k * DAY, g[q[d + "_end"][a:b]]) for k, (a, b) in enumerate(zip(c, c[1:]))]
    def new(s, k, known): t, e = s.rows[k]; return np.unique(t[~known[e]])                                  # seconds of day k with a packet of an unknown group


def score(v, new, w): return v * np.where(new, 1.0, w)


class Gate:
    """verified mode: levels fixed after K days as the r-th largest leave-one-day-out value; only a released false day joins both memories"""
    def __init__(s, days, E, K, parts):
        s.E, s.parts = E, parts; s.M = O.Memory(); [s.M.add_day(*days[k]) for k in range(K)]; n = np.zeros(E.n, int); [np.add.at(n, x, 1) for x in E.seen[:K]]; s.known = E.first | (n > 0); Y = []
        for j in range(K):
            t, i = s.M.W[j]; v = np.where(s.M.cnt[i] == 1, s.M.nn[i], 0.0) if len(t) else np.zeros(0); others = E.first | (n - np.isin(np.arange(E.n), E.seen[j]) > 0); new = np.isin(t, E.new(j, others)); Y.append([O.level(t, score(v, new, w)) for w, _ in parts])
        s.L = [sorted(y, reverse=True)[r - 1] for y, (_, r) in zip(zip(*Y), parts)]
    def acts(s, k, day):
        C, t, i = day
        if not len(t): return False
        v, new = s.M.novelty(C)[i], np.isin(t, s.E.new(k, s.known)); return any(O.level(t, score(v, new, w)) > L for (w, _), L in zip(s.parts, s.L))
    def night(s, k, day): s.M.add_day(*day); s.known = s.known.copy(); s.known[s.E.seen[k]] = True
    def first(s, v, new): e = [x[0] for (w, _), L in zip(s.parts, s.L) if len(x := O.events(np.arange(len(v)), score(v, new, w), L))]; return int(min(e)) + 1 if e else -1


def stream(z, q, d, name, settings, att, start=None):
    """rows: one per setting (false days); hits: one per setting, attack sequence, onset, rate and target (unknown or known endpoint)"""
    S = Full(z, d); days = [S.day(k, None) for k in range(S.nd)]; Es = {g: Endpoints(q, d, g) for g in {x[1] for x in settings}}; rows, hits = [], []; assert all(len(e.seen) == S.nd for e in Es.values())
    first = start or max(x[2] for x in settings)
    if S.nd <= first: return rows, hits
    G = {x[0]: Gate(days, Es[x[1]], *x[2:]) for x in settings}; false = {x: [] for x in G}; begin = {x[0]: x[2] for x in settings}; rg = np.random.default_rng(zlib.crc32(f"{name} {d}".encode())); jobs = {}
    if d == "out": [jobs.setdefault(int(rg.integers(first, S.nd)), []).append((key, i)) for key in att.keys for i in range(ONSETS)]
    for k in range(min(begin.values()), S.nd):
        cases = []
        if k in jobs:
            a, B = S.slice(k, None); sec = k * DAY + a + np.arange(len(B))
            for key, i in jobs[k]:
                for rate in RATES: P = att.thin(key, rate, rg); cases.append((key, i, rate, P[:, 0] > 0, O.cells(T.mix(B[:len(P)], P, rg))))
        for x, g in G.items():
            if k < begin[x]: continue
            if cases:
                back = np.isin(sec, g.E.new(k, g.known))
                for key, i, rate, on, C in cases: v = g.M.novelty(C); hits += [(name, x, key, i, k, rate, target, g.first(v, back[:len(on)] | (on if target == "unknown" else False))) for target in ("unknown", "known")]
            if g.acts(k, days[k]): g.night(k, days[k]); k >= first and false[x].append(k)
    return [(name, d, x, " ".join(f"{v:.6g}" for v in g.L), S.nd - first, len(false[x]), " ".join(map(str, false[x]))) for x, g in G.items()], hits


def summary(R, H, reps=4000, seed=8):
    """false days, share found per rate and target; 95 % interval of the difference to the first setting from resampled devices"""
    names = list(dict.fromkeys(R.setting)); dev = sorted(R.device.unique()); W = np.random.default_rng(seed).multinomial(len(dev), np.ones(len(dev)) / len(dev), reps); out = []; tab = {}
    for x in names:
        r = R[R.setting == x]; row = dict(setting=x, days=int(r.days.sum()), false=int(r.false.sum()), false_out=int(r[r.direction == "out"].false.sum())); f = r.groupby("device")[["false", "days"]].sum().reindex(dev).fillna(0).to_numpy(); s = W @ f; row["false_lo"], row["false_hi"] = np.quantile(s[:, 0] / s[:, 1], (.025, .975)).round(4)
        for target in ("unknown", "known"):
            for rate in RATES: h = H[(H.setting == x) & (H.rate == rate) & (H.target == target)].assign(f=lambda q: q.delay > 0).groupby("device").f.agg(["sum", "count"]).reindex(dev).fillna(0).to_numpy(); tab[x, target, rate] = h; row[f"{target}_{rate:g}"] = round(100 * h[:, 0].sum() / h[:, 1].sum(), 1); b0 = W @ tab[names[0], target, rate]; b = W @ h; row[f"{target}_{rate:g}_diff"] = "{:.1f}..{:.1f}".format(*np.quantile(100 * (b[:, 0] / b[:, 1] - b0[:, 0] / b0[:, 1]), (.025, .975)))
        out.append(row)
    return pd.DataFrame(out)


START = None


def main(days, ends, half, out, design):
    att = T.Attacks(); names = json.load(open(os.path.join(HERE, "..", "..", "data", "split.json")))[half]; rows, hits = [], []
    for n in names:
        if not (os.path.exists(p := os.path.join(days, n + ".npz")) and os.path.exists(e := os.path.join(ends, n + ".npz"))): print("no record of", n); continue
        z, q = np.load(p), np.load(e)
        for d in ("out", "in"):
            if d + "_cells" in z.files: a, b = stream(z, q, d, n, DESIGN if design else SETTINGS, att, START); rows += a; hits += b; print(n, d, a[0][4] if a else "too short", flush=True)
    R = pd.DataFrame(rows, columns="device direction setting level days false false_days".split()); H = pd.DataFrame(hits, columns="device setting sequence onset day rate target delay".split()); R.to_csv(out, index=False); H.to_csv(out[:-4] + "_attacks.csv.gz", index=False); s = summary(R, H); s.to_csv(out[:-4] + "_summary.csv", index=False); print(s.to_string(index=False))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    if len(a) != 4: sys.exit(__doc__)
    main(*a, "--design" in sys.argv)
