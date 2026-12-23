#!/usr/bin/env python3
"""Attacks on the memory of the day gate (PROTOCOL-4.md).   python poison_days.py FOLDER_WITH_NPZ"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import day_gate as G, day_gate_online as O, evaluate_days as E
DAY, K, KINDS = 86400, 9, ("learning", "frozen", "either")


def first(M, L, F, m=5, n=None):
    """seconds until the gate acts on consecutive windows F (inf: never)"""
    h = np.flatnonzero(M.novelty(O.cells(F, M.grid)) > L); n = n or m
    if len(h) < m: return np.inf
    w = np.flatnonzero(h[m - 1:] - h[:len(h) - m + 1] < n); return float(h[w[0] + m - 1] + 1) if len(w) else np.inf


def thin(a, r, rg):
    if r >= 1: return a.copy()
    m = rg.binomial(a[:, 0].astype(int), r); w = a.copy(); w[:, 1] = np.where(a[:, 0] > 0, a[:, 1] / np.maximum(a[:, 0], 1) * m, 0); w[:, 0] = m; w[:, 3] = a[:, 3] / r * (m > 1); return w


def poisoned(day, k, a, F):
    """the reduced day k with the windows F of an attack at second a of that day"""
    C, t, w = day; t0 = k * DAY + a; keep = (t < t0) | (t >= t0 + len(F)); c = O.cells(F); u, i, inv = np.unique(O.pack(c), return_index=True, return_inverse=True); have = {int(x): j for j, x in enumerate(O.pack(C))}
    new = [j for j, x in enumerate(u) if int(x) not in have]; pos = np.array([have.get(int(x), -1) for x in u]); pos[new] = len(C) + np.arange(len(new)); order = np.argsort(np.r_[t[keep], t0 + np.arange(len(F))], kind="stable")
    return np.vstack([C, c[i[new]]]), np.r_[t[keep], t0 + np.arange(len(F))][order], np.r_[w[keep], pos[inv]][order]


def main(src):
    att = np.load(os.path.join(HERE, "..", "..", "data", "attacks.npz")); keys = att.files; rg = np.random.default_rng(21); false, ramp, teach, rel = [], [], [], []
    files = {f[:-4].split("_")[0]: np.load(os.path.join(src, f)) for f in sorted(os.listdir(src)) if f.endswith(".npz")}
    for half in ("development", "test"):
        for n in E.HALF[half]:
            for d in ("out", "in"):
                if d + "_t" not in files[n]: continue
                s = E.Stream(files[n], d); nd = s.N // DAY; cut = np.searchsorted(s.t, np.arange(nd + 1) * DAY)
                if nd <= K: continue
                M, A, base, m30, L30, act = O.Memory(), None, [], O.Memory(m=10, span=30), [], {k: set() for k in KINDS + ("10 of 30",)}; snap, snap30 = {}, {}; jobs = {}
                if d == "out":
                    for j, key in enumerate(keys):
                        for D in (5, 15, 30, 1):
                            if nd - K >= D + 2: jobs.setdefault(int(rg.integers(K, nd - D)), []).append((j, D))
                for k in range(nd):
                    a, b = cut[k], cut[k + 1]; r = O.reduce_day(M.id, s.t[a:b], s.F[a:b]) if b > a else (np.zeros((0, 6), np.int64), np.zeros(0, int), np.zeros(0, int)); base.append(r)
                    if k == K: A = M.copy()
                    if k in jobs: snap[k] = M.copy(); snap30[k] = m30.copy()
                    if k >= K:
                        C = O.cells(s.F[a:b]) if b > a else np.zeros((0, 6), np.int64); u, inv = np.unique(O.pack(C), return_inverse=True) if len(C) else (np.zeros(0), np.zeros(0, int)); fz = 0.0
                        if len(C): i = np.unique(inv, return_index=True)[1]; far = np.array([int(x) not in A.id for x in u]); z = np.zeros(len(u)); z[far] = A.novelty(C[i[far]]) if far.any() else 0; fz = O.level(s.t[a:b], z[inv])
                        if fz > A.L: act["frozen"].add(k)
                    L, l30 = M.L, m30.L; y = M.add_day(*r); y30 = m30.add_day(*r)
                    if k >= K and y > L: act["learning"].add(k)
                    if k >= K and y30 > l30: act["10 of 30"].add(k)
                act["either"] = act["learning"] | act["frozen"]; false += [(half, n, d, g, nd - K, len(v)) for g, v in act.items()]
                mix = lambda k, w: (lambda a: (a, G.add_attack(s.background(k * DAY + a, len(w)), w)))(int(rg.integers(0, DAY - 301)))
                for k0, todo in jobs.items():
                    for j, D in todo:
                        q = att[keys[j]]; dev, kind = keys[j].split("|")
                        if D > 1:                                                        # slow start, one run per gate
                            P, alive, out = snap[k0].copy(), {"learning", "frozen", "either"}, {}
                            for i in range(D + 1):
                                k = k0 + i
                                if k >= nd: break
                                r = 10 ** (-3 + 3 * i / D); a, F = mix(k, thin(q, r, rg)); fl, ff = first(P, P.L, F), first(A, A.L, F)
                                for g, v in (("learning", fl), ("frozen", ff), ("either", min(fl, ff))):
                                    if g in alive and np.isfinite(v): alive.discard(g); out[g] = (r, i)
                                if not alive or "learning" in out and "frozen" in out: break
                                P.add_day(*poisoned(base[k], k, a, F))
                            ramp += [(half, n, dev, kind, D, g, *out.get(g, (np.inf, -1))) for g in KINDS]
                        else:
                            other = keys[int(rg.choice([x for x, y in enumerate(keys) if y.split("|")[1].split("/")[1] != kind.split("/")[1]]))]; k1 = k0 + 1
                            w = q.copy(); w[4::5] = 0; a, F = mix(k0, w); a1, F1 = mix(k1, q); P, P30 = snap[k0].copy(), snap30[k0].copy(); one = [first(P, P.L, F), first(A, A.L, F), first(P30, P30.L, F, 10, 30)]; clean = snap[k0].copy(); clean.add_day(*base[k0]); c30 = snap30[k0].copy(); c30.add_day(*base[k0]); day = poisoned(base[k0], k0, a, F); P.add_day(*day); P30.add_day(*day)
                            teach.append((half, n, dev, kind, *one, first(P, P.L, F1), first(A, A.L, F1), first(P30, P30.L, F1, 10, 30), first(clean, clean.L, F1), first(c30, c30.L, F1, 10, 30)))
                            a, F = mix(k0, q); P = snap[k0].copy(); P.add_day(*poisoned(base[k0], k0, a, F)); a2, F2 = mix(k1, att[other]); rel.append((half, n, dev, kind, first(P, P.L, F1), first(P, P.L, F2), first(A, A.L, F1), first(A, A.L, F2), first(clean, clean.L, F1), first(clean, clean.L, F2)))
    T = {"false": pd.DataFrame(false, columns="half device direction gate days false_days".split()), "ramp": pd.DataFrame(ramp, columns="half device source attack ramp_days gate found_at_rate found_on_day".split()),
         "teach": pd.DataFrame(teach, columns="half device source attack day1_learning day1_frozen day1_10of30 day2_learning day2_frozen day2_10of30 day2_untaught day2_untaught_10of30".split()), "release": pd.DataFrame(rel, columns="half device source attack same_learning other_learning same_frozen other_frozen same_clean other_clean".split())}
    for k, v in T.items(): v.to_csv(f"table_poison_{k}.csv", index=False)
    f = lambda x: 100 * np.isfinite(x).mean(); print(T["false"].groupby(["half", "gate"], sort=False)[["days", "false_days"]].sum().assign(per_day=lambda x: x.false_days / x.days).round(4).to_string())
    for h in ("development", "test"):
        R = T["ramp"]; R = R[R.half == h]; print(h, "slow start: found by the time full rate is reached (%), median rate when found (%), found below 10 % of the rate (%)")
        for (D, g), x in R.groupby(["ramp_days", "gate"], sort=False): v = x.found_at_rate.values; print(f"  {D:2} days {g:9} n={len(x):4} {f(v):5.1f}  {100 * np.median(v[np.isfinite(v)]):6.2f}  {100 * (v < .1).mean():5.1f}")
        for k in ("teach", "release"): x = T[k]; x = x[x.half == h]; print(h, k, "n", len(x), {c: round(f(x[c]), 1) for c in x.columns[4:]})


if __name__ == "__main__":
    if len(sys.argv) != 2: sys.exit(__doc__)
    main(sys.argv[1])
