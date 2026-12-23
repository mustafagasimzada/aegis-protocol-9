#!/usr/bin/env python3
"""Evaluates the day gate on the CIC IoT Dataset 2022 (PROTOCOL-9.md).

    python cic_eval.py FOLDER OUT        FOLDER holds the cic_*.zip of cic_sessions.py and cic_devices.csv (columns name, mac); tables go to OUT

The unit is one recording session. "Night" below is an idle session, whatever the hour.
"""
import glob, io, json, os, re, sys, zipfile, zlib
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from scipy.stats import beta
import attacks as T, day_gate_online as O
from poison_days import poisoned
from recorded_eval import features
from staged_days import second_stage
K, SHORTEST, WAIT, DRAWS, RATES, H, REPS = 19, 3600, 60, 2, (1, .1, .01), 300, 10000
GATES = {"19 nights, second largest": (19, 2, (5, 5), "verified"), "9 nights, largest": (9, 1, (5, 5), "verified"), "19 nights, largest": (19, 1, (5, 5), "verified"), "9 nights, second largest": (9, 2, (5, 5), "verified"),
         "19 nights, second largest, frozen": (19, 2, (5, 5), "frozen"), "19 nights, second largest, 10 of 30": (19, 2, (10, 30), "verified")}
NEW, OLD = list(GATES)[:2]; MEMORY, MARGIN = 9, 10           # the home: nights for the memories, nights for the margin


def load(folder):
    Z = {}
    for p in sorted(glob.glob(os.path.join(folder, "cic_*.zip"))):
        z = zipfile.ZipFile(p); Z |= {n[:-4]: np.load(io.BytesIO(z.read(n))) for n in z.namelist() if re.fullmatch(r"[AI]\d{6}\.npz", n)}
    D = pd.read_csv(os.path.join(folder, "cic_devices.csv")); mac = {n: re.sub("[^0-9a-f]", "", str(m).lower()) for n, m in zip(D.name, D.mac)}; assert all(len(m) == 12 for m in mac.values()) and len(set(mac.values())) == len(mac); return Z, mac


class Stream:
    """one device and direction over the sessions `names`; day[k] is None if the stream has no traffic in session k"""
    def __init__(s, Z, names, mac, d):
        s.day, s.F, s.D = [], [], []
        for n in names:
            i = json.loads(str(Z[n]["info"])); a = int(i["first"]); s.D.append(int(i["last"]) + 1 - a); t, F = features(Z[n], f"{mac}|{d}"); s.F.append((t - a, F)); s.day.append(O.reduce_day((), t - a, F) if len(t) else None)
    def slice(s, k, a): t, F = s.F[k]; B = np.zeros((H, 7)); u = np.searchsorted(t, [a, a + H]); B[t[u[0]:u[1]] - a] = F[u[0]:u[1]]; return B


class Gate:
    def __init__(s, days, r, rule, mode): s.M = O.Memory(m=rule[0], span=rule[1]); [s.M.add_day(*d) for d in days]; s.L, s.rule, s.mode = float(np.sort(s.M.Y)[-r]), rule, mode
    def on(s, t, C, w): return O.events(t, s.M.novelty(C)[w], s.L, *s.rule) if len(t) else np.zeros(0, np.int64)
    def night(s, day):
        """actions of one session; if there are any, the owner releases the device and a verified gate learns the session"""
        e = s.on(day[1], day[0], day[2])
        if len(e) and s.mode == "verified": s.M.add_day(*day)
        return e
    def attack(s, F): return s.on(np.arange(len(F)), O.cells(F), np.arange(len(F)))


def usable(Z, kind): return [n for n in sorted(Z) if n[0] == kind and (lambda i: i["last"] - i["first"] >= SHORTEST)(json.loads(str(Z[n]["info"])))]


def enter(Z, names, mac, k):
    """streams of the devices that send in each of the first k sessions and in at least one later one; a direction needs traffic in each of the first k as well"""
    S = {}
    for n, m in mac.items():
        out = Stream(Z, names, m, "out")
        if any(x is None for x in out.day[:k]) or all(x is None for x in out.day[k:]): continue
        S[n, "out"] = out; q = Stream(Z, names, m, "in")
        if not any(x is None for x in q.day[:k]): S[n, "in"] = q
    return S


def judge(S, names, gates, first, att, mac, part):
    """false sessions from session `first` on, and attacks added to the outbound traffic of those sessions, the same ones for every gate"""
    false, found = [], []
    for (n, d), s in S.items():
        rg = np.random.default_rng(zlib.crc32(f"{mac[n]}{d}{part}".encode())); jobs = {}; late = [k for k in range(first, len(names)) if s.day[k] is not None]
        if d == "out" and late:
            for key in att.keys:
                for _ in range(DRAWS):
                    k = int(rg.choice(late)); a = int(rg.integers(0, s.D[k] - H)); w = {r: att.thin(key, r, rg) for r in RATES}; jobs.setdefault(k, []).append((key, {r: T.mix(s.slice(k, a)[:len(x)], x, rg) for r, x in w.items()}))
        for g, (m, r, rule, mode) in gates.items():
            q = Gate(s.day[:m], r, rule, mode)
            for k in range(m, len(names)):
                if s.day[k] is None: continue
                for key, X in jobs.get(k, ()):
                    for r_, F in X.items(): e = q.attack(F); found.append((part, n, g, key, names[k], r_, int(e[0]) + 1 if len(e) else -1, bool(len(e) and (e >= e[0] + WAIT).any())))
                e = q.night(s.day[k])
                if k >= first: false.append((part, n, d, g, names[k], len(e), len(second_stage(e, e, WAIT))))
    return false, found


def infected(S, names, att, mac):
    """one random commissioning night holds an attack; is an attack of another kind found afterwards? As infected_days.py"""
    R = []; kind = [k.split("|")[1].split("/")[1] for k in att.keys]
    for (n, d), s in S.items():
        late = [k for k in range(K, len(names)) if s.day[k] is not None]
        if d != "out": continue
        rg = np.random.default_rng(zlib.crc32(f"{mac[n]}infected".encode()))
        for i, key in enumerate(att.keys):
            j, k = int(rg.integers(K)), int(rg.choice(late)); o = att.keys[int(rg.choice([x for x in range(len(att.keys)) if kind[x] != kind[i]]))]; w, v = att.seconds(key), att.seconds(o); a, b = (int(rg.integers(0, s.D[x] - H)) for x in (j, k))
            bad = poisoned(s.day[j], 0, a, T.mix(s.slice(j, a)[:len(w)], w, rg)); same, other = T.mix(s.slice(k, b)[:len(w)], w, rg), T.mix(s.slice(k, b)[:len(v)], v, rg); days = list(s.day[:K]); days[j] = bad
            for r in (1, 2): q = Gate(days, r, (5, 5), "frozen"); R.append((n, r, key, len(q.attack(same)) > 0, len(q.attack(other)) > 0, len(q.on(s.day[k][1], s.day[k][0], s.day[k][2])) > 0))
    return pd.DataFrame(R, columns="device r attack same other false_night".split())


def home(S, names):
    """all devices of the lab on the same night: quarantine above the own level, or above the level that the whole home shares"""
    G, m = {}, np.zeros(MARGIN)
    for s, x in S.items(): M = Gate(x.day[:MEMORY], 1, (5, 5), "frozen"); y = [O.level(c[1], M.M.novelty(c[0])[c[2]]) for c in x.day[MEMORY:K]]; m = np.maximum(m, np.array(y) - M.L); G[s] = (Gate(x.day[:K], 2, (5, 5), "verified"), M.L)
    c = float(m.max()); R = []
    for k in range(K, len(names)):
        v = dict.fromkeys(("capped", "own level, after 60 s", "level of the home, at once", "level of the home, after 60 s"), 0)
        for s, (g, L) in G.items():
            x = S[s].day[k]
            if x is None: continue
            z = g.M.novelty(x[0])[x[2]]; e2 = O.events(x[1], z, max(g.L, L + c)); e = g.night(x); v["capped"] += len(e) > 0; v["own level, after 60 s"] += len(second_stage(e, e, WAIT)) > 0; v["level of the home, at once"] += len(e2) > 0; v["level of the home, after 60 s"] += len(second_stage(e, e2, WAIT)) > 0
        R.append(dict(night=names[k], streams=sum(S[s].day[k] is not None for s in S), margin=c) | {a: int(b) for a, b in v.items()})
    return pd.DataFrame(R)


def shuffled(S, names, reps=100):
    """nights in random order: share of streams on which the frozen form of the new gate acts on the twentieth"""
    hit = n = 0
    for (dev, d), s in S.items():
        base = [x for x in s.day if x is not None]; rg = np.random.default_rng(5)
        for _ in range(reps): o = rg.permutation(len(base))[:K + 1]; q = Gate([base[i] for i in o[:K]], 2, (5, 5), "frozen"); x = base[o[K]]; hit += len(q.on(x[1], x[0], x[2])) > 0; n += 1
    return hit / n


def interval(top, bottom, W):
    """ratio of sums over groups of devices, with a 95 % interval from resampled groups"""
    top, bottom = np.asarray(top, float), np.asarray(bottom, float); b = W @ bottom; v = (W @ top)[b > 0] / b[b > 0]; return top.sum() / bottom.sum(), *np.quantile(v, (.025, .975))


def endpoints(F, A, mac):
    """groups are devices whose hardware addresses share the first three bytes, that is usually the maker"""
    grp = {n: m[:6] for n, m in mac.items()}; F, A = F.assign(group=F.device.map(grp), bad=F.actions > 0, cut=F.quarantines > 0), A.assign(group=A.device.map(grp), hit=A.second > 0); names = sorted(set(F.group)); W = np.random.default_rng(7).multinomial(len(names), np.ones(len(names)) / len(names), REPS); by = lambda x: x.reindex(names).fillna(0); rows = []
    for (p, g), x in F.groupby(["part", "gate"], sort=False):
        q = x.groupby("group"); n = by(q.bad.size()); r = dict(part=p, gate=g, stream_nights=len(x), false_nights=int(x.bad.sum()), quarantined_nights=int(x.cut.sum())); r |= dict(zip(("false_share", "false_lo", "false_hi"), interval(by(q.bad.sum()), n, W))) | dict(exact_hi=float(beta.ppf(.975, x.bad.sum() + 1, len(x) - x.bad.sum())))
        for rate in RATES: y = A[(A.part == p) & (A.gate == g) & (A.rate == rate)]; z = y.groupby("group"); r |= dict(zip((f"found_{rate}", f"lo_{rate}", f"hi_{rate}"), (100 * v for v in interval(by(z.hit.sum()), by(z.hit.size()), W)))) | {f"quarantined_{rate}": 100 * y.quarantined.mean(), f"delay_{rate}": float(y.second[y.hit].median())}
        rows.append(r)
    P = pd.DataFrame(rows); a, b = (A[(A.part == "idle") & (A.rate == .1) & (A.gate == g)].groupby("group").hit for g in (NEW, OLD)); n = by(a.size()); d = interval(by(a.sum()) - by(b.sum()), n, W); x = P[(P.part == "idle") & (P.gate == NEW)].iloc[0]
    return P, dict(groups=len(names), errors=dict(share=x.false_share, low=x.false_lo, high=x.false_hi, exact_high=x.exact_hi, allowed=.1, met=bool(max(x.false_hi, x.exact_hi) < .1)), detection=dict(difference_in_points=100 * d[0], low=100 * d[1], high=100 * d[2], met=bool(d[1] > 0)))


def main(src, out):
    Z, mac = load(src); os.makedirs(out, exist_ok=True); att = T.Attacks(); idle, active = usable(Z, "I"), usable(Z, "A"); p = lambda n: os.path.join(out, n); info = dict(sessions=len(Z), idle=idle, active=active, listed=len(mac))
    assert len(idle) > K, "too few idle sessions"
    S = enter(Z, idle, mac, K); info |= dict(devices=sorted({n for n, _ in S}), left_out=sorted(set(mac) - {n for n, _ in S}), streams=len(S), judged_nights=idle[K:]); print(json.dumps(info, indent=1))
    f, a = judge(S, idle, GATES, K, att, mac, "idle"); I = infected(S, idle, att, mac); I.to_csv(p("infected.csv.gz"), index=False); N = home(S, idle); N.to_csv(p("home.csv"), index=False); info["shuffled"] = shuffled(S, idle)
    if len(active) > 9:
        S2 = enter(Z, active, mac, 9); f2, a2 = judge(S2, active, {OLD: GATES[OLD]}, 9, att, mac, "active"); f += f2; a += a2; info |= dict(active_devices=len({n for n, _ in S2}), active_streams=len(S2)); n = h = 0
        for (dev, d), s in S.items():                                        # commissioned while nobody was there, then used
            g = Gate(s.day[:K], 2, (5, 5), "frozen"); x = [v for v in Stream(Z, active, mac[dev], d).day if v is not None]; n += len(x); h += sum(len(g.on(v[1], v[0], v[2])) > 0 for v in x)
        info |= dict(idle_gate_on_active_sessions=[h, n])
    F = pd.DataFrame(f, columns="part device direction gate session actions quarantines".split()); A = pd.DataFrame(a, columns="part device gate attack session rate second quarantined".split()); P, E = endpoints(F, A, mac); info |= dict(endpoints=E, infected={f"{w}, r={r}": 100 * float(x[w].mean()) for r, x in I.groupby("r") for w in ("same", "other", "false_night")})
    F.to_csv(p("false_nights.csv"), index=False); A.to_csv(p("attacks.csv.gz"), index=False); P.to_csv(p("summary.csv"), index=False); json.dump(info, open(p("summary.json"), "w"), indent=1); print(P.round(3).to_string()); print(N.to_string()); print(json.dumps({k: info[k] for k in ("endpoints", "infected", "shuffled")}, indent=1))


if __name__ == "__main__":
    if len(sys.argv) != 3: sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
