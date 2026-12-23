#!/usr/bin/env python3
"""Evaluates the gates on attacks that were recorded on real devices (PROTOCOL-7.md).

    python recorded_eval.py FOLDER OUT       FOLDER holds the recorded_*.zip of recorded_attacks.py; tables are written to OUT
"""
import glob, io, os, re, sys, zipfile
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_unsw as U, day_gate_online as O, detectors as D, endpoint_gate as G
from recorded_attacks import MACS, BLOCKS
AFTER = 60                                                                       # an action up to this many seconds after the end still counts
QUIET = {"june": {"18-05-28", "18-05-29", "18-05-30", "18-05-31", "18-06-18", "18-06-19"}, "october": {"18-10-19", "18-10-28", "18-10-29"}}      # watched days from the folder "benign" of the collection


def load(folder):
    """arrays of all archives, and the list of attacks: device, start, end, kind, rate, path"""
    Z = {}; A = []
    for p in sorted(glob.glob(os.path.join(folder, "recorded_*.zip"))):
        z = zipfile.ZipFile(p)
        for n in z.namelist():
            if n.endswith(".npz"): Z[n[:-4]] = np.load(io.BytesIO(z.read(n)))
            elif n == "annotations.zip": ann = zipfile.ZipFile(io.BytesIO(z.read(n)))
    name = {m: n for n, m in MACS.items()}
    for f in ann.namelist():
        if (m := re.fullmatch(r"(?:.*/)?([0-9a-f]{12})\.csv", f)) and "__MACOSX" not in f:
            for l in ann.read(f).decode().split():
                x = l.split(","); k = re.fullmatch(r"([A-Za-z]+?)(\d+)([LW]2D(?:2[LW])?)", x[-1]); A.append((name[m[1]], int(x[0]), int(x[1]), k[1], int(k[2]), k[3]))
    return Z, pd.DataFrame(A, columns="device start end kind rate path".split()).sort_values(["start", "device"]).reset_index(drop=True)


def features(z, key):
    if key + "|t" not in z.files: return np.zeros(0, np.int64), np.zeros((0, 7))
    n, by, pe, sy = z[key + "|X"].astype(float).T; return z[key + "|t"].astype(np.int64), U.phi(np.c_[n, by, by / n, z[key + "|gap"].astype(float), n, pe, sy / n])


class DayGate:
    """published gate in verified mode; rule (m, n): m of the last n seconds"""
    def __init__(s, fit, rule):
        s.rule = rule; s.M = O.Memory(m=rule[0], span=rule[1])
        for t, F in fit: s.M.add_day(*O.reduce_day(s.M.id, t, F))
        s.L = s.M.L
    def events(s, t, F, k): return O.events(t, s.M.novelty(O.cells(F)), s.L, *s.rule) if len(t) else np.zeros(0, np.int64)
    def release(s, t, F, k): s.M.add_day(*O.reduce_day(s.M.id, t, F))


class EndpointGate:
    """gate of PROTOCOL-8.md; days are counted as in the endpoint file, commissioning days first"""
    def __init__(s, fit, E, parts): s.days = []; M = O.Memory(); [s.days.append(O.reduce_day(M.id, t, F)) or M.add_day(*s.days[-1]) for t, F in fit]; s.g = G.Gate(s.days, E, len(fit), parts)
    def events(s, t, F, k):
        if not len(t): return np.zeros(0, np.int64)
        v, new = s.g.M.novelty(O.cells(F)), np.isin(t, s.g.E.new(k, s.g.known)); return np.unique(np.concatenate([O.events(t, G.score(v, new, w), L) for (w, _), L in zip(s.g.parts, s.g.L)]))
    def release(s, t, F, k): s.g.night(k, O.reduce_day(s.g.M.id, t, F))


class Detector:
    """learned detector. usual, usual_5: trained on six commissioning days, threshold from the other three. day: trained on the first day, level = largest value of the other eight"""
    def __init__(s, Det, how, fit):
        rg = np.random.default_rng(7); pick = lambda F: F[np.sort(rg.choice(len(F), 50000, replace=False))] if len(F) > 50000 else F; s.how, s.w = how, 1
        a, b = (fit[:1], fit[1:]) if how == "day" else (fit[:6], fit[6:]); X = np.concatenate([F for _, F in a]); s.ok = len(X) >= 50 and sum(len(t) for t, _ in b) >= 20
        if not s.ok: return
        s.m = Det().fit(pick(X))
        if how == "day": s.L = max(O.level(t, s.m.score(F)) if len(t) else 0.0 for t, F in b)
        else: s.L, s.w = D.usual(Det.name, s.m.score(np.concatenate([F for _, F in b])))
    def events(s, t, F, k):
        if not (s.ok and len(t)): return np.zeros(0, np.int64)
        z = s.m.score(F); return t[D.vote(z > s.L, s.w)] if s.how == "usual" else O.events(t, z, s.L)
    def release(s, t, F, k): pass


class Ends(G.Endpoints):
    """endpoint file of recorded_attacks.py: seconds are absolute, and day k is the k-th file"""
    def __init__(s, q, key, kind="/24+port"):
        g = np.unique(np.c_[q[G.LEVELS[kind]], q["ends_proto"].astype(int), q["ends_port"].astype(int)], axis=0, return_inverse=True)[1].ravel(); s.n = int(g.max()) + 1; s.first = np.zeros(s.n, bool); c = np.r_[0, np.cumsum(q[key + "|seen_n"])]; s.seen = [np.unique(g[q[key + "|seen"][a:b]]) for a, b in zip(c, c[1:])]; r = q[key + "|day"]; c = np.searchsorted(r, np.arange(len(s.seen) + 1)); s.rows = [(q[key + "|t"][a:b].astype(np.int64), g[q[key + "|end"][a:b]]) for a, b in zip(c, c[1:])]


def rules(fit, E):
    R = {"day gate": DayGate(fit, (5, 5)), "day gate, 10 of 30": DayGate(fit, (10, 30))} | {f"{x[0]} (protocol 8)": EndpointGate(fit, E, x[3]) for x in G.SETTINGS[1:2]}
    return R | {f"{Det.name}, {how}": Detector(Det, how, fit) for Det in D.ALL for how in ("usual", "usual_5", "day")}


def evaluate(Z, A, blocks=BLOCKS, quiet=QUIET):
    att, days = [], []
    for b, (fit, watch) in blocks.items():
        q = Z[f"endpoints_{b}"]; assert q["days"].tolist() == fit + watch, "days are missing"
        for n in MACS:
            S = {d: [features(Z[x], f"{n}|{d}") for x in fit + watch] for d in ("out", "in")}
            if not all(len(t) for t, _ in S["out"][:len(fit)]): days.append((b, n, "", "", "does not enter", "", 0)); continue
            for d in S:
                if not all(len(t) for t, _ in S[d][:len(fit)]): continue
                R = rules(S[d][:len(fit)], Ends(q, f"{n}|{d}"))
                for k, x in enumerate(watch, len(fit)):
                    t, F = S[d][k]
                    if not len(t): continue
                    both = np.concatenate([S["out"][k][0], S["in"][k][0]]); here = A[(A.device == n) & (A.end >= both.min()) & (A.start <= both.max())]
                    for r, g in R.items():
                        e = g.events(t, F, k); out = np.ones(len(e), bool)
                        for i, a in here.iterrows(): w = (e >= a.start) & (e <= a.end + AFTER); out &= ~w; u = np.searchsorted(t, [a.start, a.end + 1]); att.append((b, n, d, i, r, int(np.exp(F[u[0]:u[1], 0]).sum() - (u[1] - u[0]) + .5), int(e[w][0] - a.start) if w.any() else -1))
                        days.append((b, n, d, x, "quiet" if x in quiet[b] else "attack folder", r, int(out.sum()))); x in quiet[b] and not len(here) and len(e) and g.release(t, F, k)
    return pd.DataFrame(att, columns="block device direction attack rule packets delay".split()), pd.DataFrame(days, columns="block device direction day kind rule actions".split())


def tables(att, days, A, reps=4000):
    """attacks found in at least one direction, per rate; false days on quiet days; intervals from resampled devices"""
    g = att.groupby(["attack", "rule"], sort=False); T = g.agg(packets=("packets", "sum"), found=("delay", lambda v: (v >= 0).any()), delay=("delay", lambda v: v[v >= 0].min() if (v >= 0).any() else np.nan)).reset_index().join(A, on="attack"); T = T[T.packets > 0]; rows = []; names = sorted(T.device.unique()); W = np.random.default_rng(7).multinomial(len(names), np.ones(len(names)) / len(names), reps); q = days[days.kind == "quiet"]; o = days[days.kind == "attack folder"]
    for r, x in T.groupby("rule", sort=False):
        w = q[q.rule == r]; y = o[o.rule == r]; row = dict(rule=r, quiet_days=len(w), false_days=int((w.actions > 0).sum()), other_days=len(y), other_days_with_action=int((y.actions > 0).sum()))
        for c in (100, 10, 1): h = x[x.rate == c].groupby("device").found.agg(["sum", "count"]).reindex(names).fillna(0).to_numpy(float); s = W @ h; ok = s[:, 1] > 0; row |= {f"n_{c}": int(h[:, 1].sum()), f"found_{c}": int(h[:, 0].sum()), f"ci_{c}": "{:.0f}-{:.0f}".format(*np.quantile(100 * s[ok, 0] / s[ok, 1], (.025, .975))), f"delay_{c}": x[(x.rate == c) & x.found].delay.median()}
        rows.append(row)
    kind = T.pivot_table(index=["kind", "path", "rate"], columns="rule", values="found", aggfunc=["sum", "count"], sort=False); return T, pd.DataFrame(rows), kind


if __name__ == "__main__":
    if len(sys.argv) != 3: sys.exit(__doc__)
    Z, A = load(sys.argv[1]); os.makedirs(sys.argv[2], exist_ok=True); p = lambda n: os.path.join(sys.argv[2], n); print(len(A), "attacks in the list"); att, days = evaluate(Z, A); T, S, K = tables(att, days, A)
    A.to_csv(p("attacks.csv")); att.to_csv(p("attack_rows.csv.gz"), index=False); days.to_csv(p("day_rows.csv"), index=False); T.to_csv(p("attacks_found.csv.gz"), index=False); S.to_csv(p("summary.csv"), index=False); K.to_csv(p("by_kind.csv")); print(len(set(A.index) - set(T.attack)), "attacks without any packet of the device in the files"); print(S.to_string(index=False))
