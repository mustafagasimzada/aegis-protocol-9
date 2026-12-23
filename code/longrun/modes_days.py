#!/usr/bin/env python3
"""Three ways to run the day gate, and attacks on each (PROTOCOL-4.md, addendum).

    python modes_days.py FOLDER            FOLDER: files of export_unsw.py, or of full_days.py (complete traces)
"""
import json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import day_gate_online as O, evaluate_days as E
import attacks as T
from poison_days import poisoned
DAY, K, H = 86400, 9, 300
RULES = {"5 of 5": (5, 5), "10 of 30": (10, 30)}; MODES = ("learning", "verified", "frozen"); GATES = [(r, m) for r in RULES for m in MODES]
PAUSE = {"4 of 5 s": (5, 4), "1 of 2 s": (2, 1), "1 of 3 s": (3, 1), "1 of 4 s": (4, 1)}; NONE = (np.zeros((0, 6), np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64))


class Extract:
    """days of one stream from the extract of unusual seconds"""
    def __init__(s, z, d): s.s = E.Stream(z, d); s.nd = s.s.N // DAY; s.cut = np.searchsorted(s.s.t, np.arange(s.nd + 1) * DAY)
    def day(s, k, ids): a, b = s.cut[k], s.cut[k + 1]; return O.reduce_day(ids, s.s.t[a:b], s.s.F[a:b]) if b > a else NONE
    def slice(s, k, rg): a = int(rg.integers(0, DAY - H)); return a, s.s.background(k * DAY + a, H)


class Full:
    """days of one stream as full_days.py keeps them: all cells, the seconds with a cell unknown to the commissioning days, one background slice per day"""
    def __init__(s, z, d): s.z = {k: z[f"{d}_{k}"] for k in ("n", "m", "cells", "t", "w", "start", "background")}; s.nd = len(s.z["n"]); s.c = np.r_[0, np.cumsum(s.z["n"])]; s.v = np.r_[0, np.cumsum(s.z["m"])]
    def day(s, k, ids): return s.z["cells"][s.c[k]:s.c[k + 1]].astype(np.int64), s.z["t"][s.v[k]:s.v[k + 1]].astype(np.int64), s.z["w"][s.v[k]:s.v[k + 1]].astype(np.int64)
    def slice(s, k, rg): return int(s.z["start"][k]), s.z["background"][k].astype(float)


class Gate:
    def __init__(s, rule, mode, M): s.rule, s.mode, s.M, s.L = rule, mode, M.copy(), M.L
    def copy(s): c = object.__new__(Gate); c.rule, c.mode, c.L = s.rule, s.mode, s.L; c.M = s.M if s.mode == "frozen" else s.M.copy(); return c
    def today(s, day): return O.level(day[1], s.M.novelty(day[0])[day[2]], s.rule[0], s.rule[1]) if len(day[1]) else 0.0
    def night(s, day, released):
        """released: the gate acted on this day and the owner let the device go"""
        if s.mode == "learning": s.M.add_day(*day); s.L = s.M.L
        elif s.mode == "verified" and released: s.M.add_day(*day)
    def first(s, F):
        m, n = s.rule; h = np.flatnonzero(s.M.novelty(O.cells(F)) > s.L)
        if len(h) < m: return np.inf
        w = np.flatnonzero(h[m - 1:] - h[:len(h) - m + 1] < n); return float(h[w[0] + m - 1] + 1) if len(w) else np.inf


def main(src):
    att = T.Attacks(); keys = att.keys; rg = np.random.default_rng(22); rows = []; fl = []; events = []
    files = {f[:-4].split("_")[0] if "_" in f else f[:-4]: np.load(os.path.join(src, f)) for f in sorted(os.listdir(src)) if f.endswith(".npz") and f != "stream_params.npz"}; kinds = {k: k.split("|")[1] for k in keys}
    own = os.path.join(src, "split.json"); HALF = json.load(open(own)) if os.path.exists(own) else E.HALF          # an external record brings its own list of devices
    for half in ("development", "test"):
        for n in HALF[half]:
            for d in ("out", "in"):
                z = files.get(n)
                if z is None or not any(k.startswith(d + "_") for k in z.files): continue
                S = Full(z, d) if d + "_cells" in z.files else Extract(z, d)
                if S.nd <= K: continue
                base = []; Ms = {r: O.Memory(m=v[0], span=v[1]) for r, v in RULES.items()}; jobs = {}; false = {g: 0 for g in GATES}
                if d == "out":
                    for key in keys:
                        for _ in range(4): jobs.setdefault(int(rg.integers(K, S.nd)), []).append(("detect", key, 0))
                        for D in (5, 15, 30): S.nd - K >= D + 2 and jobs.setdefault(int(rg.integers(K, S.nd - D)), []).append(("slow", key, D))
                        for what, x in [("pause", p) for p in PAUSE] + [("release", 0)]: S.nd - K >= 3 and jobs.setdefault(int(rg.integers(K, S.nd - 1)), []).append((what, key, x))
                late = []
                for k in range(S.nd):
                    if k == K: Gs = {(r, m): Gate(RULES[r], m, Ms[r]) for r, m in GATES}; ids = dict(Gs[GATES[0]].M.id)
                    day = S.day(k, Ms["5 of 5"].id if k < K else ids); base.append(day)
                    if k < K: [M.add_day(*day) for M in Ms.values()]; continue
                    if k in jobs: late.append((k, {g: v.copy() for g, v in Gs.items()}))
                    for g, v in Gs.items():
                        act = v.today(day) > v.L; false[g] += act
                        if act: b, l = O.blocks(O.events(day[1], v.M.novelty(day[0])[day[2]], v.L, *v.rule)); events.append((half, n, d, *g, k, int(b[0]), int(l.sum()), len(l), int(l.max())))
                        v.night(day, act)
                fl += [(half, n, d, *g, S.nd - K, c) for g, c in false.items()]
                mix = lambda k, w: (lambda a, B: (a, T.mix(B[:len(w)], w, rg)))(*S.slice(k, rg)); put = lambda what, key, x, **v: rows.append(dict(half=half, device=n, source=key.split("|")[0], attack=kinds[key], experiment=what, setting=x, **v))
                for k0, G0 in late:
                    for what, key, x in jobs[k0]:
                        q = att.seconds(key)
                        if what == "detect":
                            for r in (1, .1, .01):
                                F = mix(k0, att.thin(key, r, rg))[1]
                                for g, v in G0.items(): put(what, key, r, rule=g[0], mode=g[1], found=v.first(F))
                            continue
                        P = {g: v.copy() for g, v in G0.items()}; add = lambda P, k, a, F, hit: [v.night(poisoned(base[k], k, a, F), False) for g, v in P.items() if not hit.get(g)]
                        if what == "slow":
                            out = {}
                            for i in range(x + 1):
                                k = k0 + i; r = 10 ** (-3 + 3 * i / x); a, F = mix(k, att.thin(key, r, rg))
                                for g, v in P.items():
                                    if g not in out:
                                        if np.isfinite(v.first(F)): out[g] = r
                                        else: v.night(poisoned(base[k], k, a, F), v.today(base[k]) > v.L)
                                if len(out) == len(P): break
                            for g in GATES: put(what, key, x, rule=g[0], mode=g[1], found=out.get(g, np.inf))
                        elif what == "pause":
                            a, F = mix(k0, T.pause(q, *PAUSE[x])); F2 = mix(k0 + 1, q)[1]
                            for g, v in P.items():
                                one = v.first(F)
                                if np.isfinite(one): v.night(base[k0], v.today(base[k0]) > v.L)
                                else: v.night(poisoned(base[k0], k0, a, F), v.today(base[k0]) > v.L)
                                put(what, key, x, rule=g[0], mode=g[1], found=one, next_day=v.first(F2))
                        else:
                            o = keys[int(rg.choice([i for i, y in enumerate(keys) if kinds[y].split("/")[1] != kinds[key].split("/")[1]]))]; a, F = mix(k0, q); F2, F3 = mix(k0 + 1, q)[1], mix(k0 + 1, att.seconds(o))[1]
                            for g, v in P.items(): one = v.first(F); v.night(poisoned(base[k0], k0, a, F), True); put(what, key, "same", rule=g[0], mode=g[1], found=one, next_day=v.first(F2)); put(what, key, "other", rule=g[0], mode=g[1], found=one, next_day=v.first(F3))
    R, F = pd.DataFrame(rows), pd.DataFrame(fl, columns="half device direction rule mode days false_days".split()); R.to_csv("table_modes_attacks.csv", index=False); F.to_csv("table_modes_false.csv", index=False); pd.DataFrame(events, columns="half device direction rule mode day second blocked_s interruptions longest_s".split()).to_csv("table_modes_events.csv", index=False); report(R, F)


def report(R, F):
    if "next_day" not in R: R = R.assign(next_day=np.nan)          # no stream is long enough for the two-day attacks
    ok = lambda x: 100 * np.isfinite(x.astype(float)).mean() if len(x) else np.nan
    for h in F.half.unique():
        f = F[F.half == h].groupby(["rule", "mode"])[["days", "false_days"]].sum(); r = R[R.half == h]; print(h, "stream-days", f.days.iloc[0]); T = {}
        for g in GATES:
            x = r[(r["rule"] == g[0]) & (r["mode"] == g[1])]; e = lambda w, s: x[(x.experiment == w) & (x.setting.astype(str) == str(s))]; c = {"false days": f.loc[g].false_days}
            for s in (1, .1, .01): c[f"found at x{s}"] = ok(e("detect", s).found)
            v = e("detect", 1).found; c["median delay (s)"] = np.median(v[np.isfinite(v)])
            for s in (5, 15, 30): c[f"slow start, {s} d"] = ok(e("slow", s).found)
            for s in PAUSE: y = e("pause", s); c[f"active {s}: day 1"] = ok(y.found); c[f"active {s}: by day 2"] = 100 * (np.isfinite(y.found) | np.isfinite(y.next_day)).mean()
            for s in ("same", "other"): c[f"after a wrong release, {s}"] = ok(e("release", s).next_day)
            T[f"{g[1]}, {g[0]}"] = c
        print(pd.DataFrame(T).round(1).to_string())


if __name__ == "__main__":
    if len(sys.argv) != 2: sys.exit(__doc__)
    main(sys.argv[1])
