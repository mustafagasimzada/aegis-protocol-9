#!/usr/bin/env python3
"""Cap first, quarantine only what lasts, and one budget for a whole home (exploratory, version 19)

    python staged_days.py FOLDER NAME [HALF]        FOLDER: day records of full_days.py or external_days.py, unpacked; NAME: suffix of the tables

Staged action. The first action of the verified gate limits the device to its caps and asks the owner. The device is quarantined only if the gate
acts again at least WAIT seconds later while that block is in force. Every quarantine is preceded by an action, so all bounds of the gate hold.
The owner answers every question on the same evening, and a released day joins the memory. In the variant "asks after quarantine" the owner is asked
only about quarantines, and days on which the device was merely capped are not learned.

Home budget. The k-th day of a home is the tuple of the k-th days of its streams. K days fill the memories and set a level per stream, J more days
measure by how much the worst stream of the home exceeds its own level (the margin). A stream is quarantined only above its level plus the r-th largest of
these J margins. If the home-days are exchangeable, a healthy home-day has a quarantine on any device with probability at most r / (J + 1)
(Corollary 5), whatever the number of devices and however they depend on each other.

The attacks run at full rate; the last four columns repeat every draw at 10 % and 1 % of the packets (a cap or a quarantine after 60 s, yes or no).

Writes table_staged_false_NAME.csv (one row per stream, gate and day with an action), table_staged_attacks_NAME.csv.gz (one row per draw and gate),
table_staged_home_NAME.csv (one row per home, rule and healthy home-day) and table_staged_found_NAME.csv.gz (attacks at the levels of the home).
"""
import json, os, sys, zlib
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import attacks as T, day_gate_online as O, gateway_gate as W
from modes_days import Full
GATES = {"9 days, largest": (9, 1), "19 days, second largest": (19, 2), "9 days, asks after quarantine": (9, 1)}; ATTACKED = tuple(GATES)[:2]; WAITS = (30, 60, 120, 240); K, J, DRAWS, RUN = 9, 10, 2, 5
HOMES = {"margin, largest": 1, "margin, second largest": 2, "one level for all": 0}


def commission(days, r=1):
    """memory of the days and the r-th largest leave-one-out value"""
    M = O.Memory(); [M.add_day(*d) for d in days]; return M, float(np.sort(M.Y)[-r])


def second_stage(e1, e2, wait, hold=O.HOLD):
    """first second at which each block of e1 turns into a quarantine: a second of e2 at least `wait` after the block began and before it ends"""
    out = []
    for b, l in zip(*W.cut_blocks(e1, hold=hold)): x = e2[(e2 >= b + wait) & (e2 < b + l)]; out += [(int(x[0]), int(b + l - x[0]))] if len(x) else []
    return out


def main(src, name, only=None):
    own = os.path.join(src, "split.json"); half = json.load(open(own if os.path.exists(own) else os.path.join(HERE, "..", "..", "data", "split.json"))); att = T.Attacks(); fl, at, hm, fo = [], [], [], []
    for h, names in half.items():
        if only and h != only: continue
        home = {}
        for n in names:
            f = os.path.join(src, n + ".npz")
            if not os.path.exists(f): continue
            z = np.load(f)
            for d in ("out", "in"):
                if d + "_cells" not in z.files: continue
                S = Full(z, d)
                if S.nd <= K: continue
                base = [S.day(k, None) for k in range(S.nd)]; sec = [x[1] - k * O.DAY for k, x in enumerate(base)]; rg, rg2 = (np.random.default_rng(zlib.crc32((n + d + w).encode())) for w in ("staged", "thinned")); draws = {}
                if d == "out":
                    for key in att.keys:
                        for g in ATTACKED:
                            Kg = GATES[g][0]
                            for _ in range(DRAWS if S.nd > Kg else 0): draws.setdefault((g, int(rg.integers(Kg, S.nd))), []).append(key)
                for g, (Kg, r) in GATES.items():
                    if S.nd <= Kg: continue
                    M, L = commission(base[:Kg], r); cap = float(z["out_cap"][Kg - 1]) if d == "out" else np.nan
                    for k in range(Kg, S.nd):
                        C, _, i = base[k]; v = M.novelty(C)[i] if len(i) else np.zeros(0); e = O.events(sec[k], v, L)
                        for key in draws.get((g, k), ()):
                            w = att.seconds(key); B = S.slice(k, None)[1][:len(w)]; F = T.mix(B, w, rg); q = O.events(np.arange(len(w)), M.novelty(O.cells(F)), L); m = np.expm1(F[:, 0]); keep = np.minimum(1, cap / np.maximum(m, 1)); p = w[:, 0]; s = np.arange(len(w)); one = q[0] + 1 if len(q) else np.inf
                            row = [h, n, key, g, k, len(w), p.sum(), one, (p * (s < one)).sum(), (p * keep * (s < one)).sum(), (p * keep).sum()]
                            for x in WAITS: y = q[q >= q[0] + x] if len(q) else q; two = y[0] + 1 if len(y) else np.inf; soft = np.where(s < one, 1, keep) * (s < two); row += [two, (p * soft).sum(), (p * keep * (s < two)).sum()]
                            for x in (.1, .01): q2 = O.events(np.arange(len(w)), M.novelty(O.cells(T.mix(B, att.thin(key, x, rg2), rg2))), L); row += [len(q2) > 0, bool(len(q2) and (q2 >= q2[0] + 60).any())]
                            at.append(row)
                        if len(e):
                            b, l = W.cut_blocks(e); fl.append([h, n, d, g, k, int(b[0]), len(l), int(l.sum()), *(y for x in WAITS for y in (lambda s2: (len(s2), sum(u[1] for u in s2)))(second_stage(e, e, x)))]); asked = g in ATTACKED or len(second_stage(e, e, 60)) > 0; asked and M.add_day(*base[k])
                    fl.append([h, n, d, g, -1, S.nd - Kg, 0, 0] + [0] * 2 * len(WAITS))                       # -1: number of monitored days
                if S.nd > K + J: home[n, d] = base, sec
        # ---- the home: the k-th day of every stream together
        if not home: continue
        G = {}
        for s, (base, sec) in home.items():
            M, L = commission(base[:K]); Y = [O.level(sec[k], M.novelty(base[k][0])[base[k][2]]) if len(base[k][1]) else 0.0 for k in range(K, K + J)]; M19, L19 = commission(base[:K + J], 2); G[s] = dict(L=L, margin=np.array(Y) - L, M=M19, soft=L19, loo=max(M19.Y))
        worst = np.sort(np.max([g["margin"] for g in G.values()], 0)); one = max(g["loo"] for g in G.values()); level = {}
        for rule, r in HOMES.items():
            for s, g in G.items(): level[rule, s] = max(g["soft"], g["L"] + max(worst[-r], 0) if r else one)
        for k in range(K + J, max(len(b) for b, _ in home.values())):
            here = [s for s in home if len(home[s][0]) > k]; c = {(what, rule): 0 for what in ("at once", "after 60 s") for rule in ("own level", *HOMES)}
            for s in here:
                base, sec = home[s]; g = G[s]; C, _, i = base[k]; v = g["M"].novelty(C)[i] if len(i) else np.zeros(0); e = O.events(sec[k], v, g["soft"]); c["at once", "own level"] += len(e) > 0; c["after 60 s", "own level"] += len(second_stage(e, e, 60)) > 0
                for rule in HOMES: e2 = O.events(sec[k], v, level[rule, s]); c["at once", rule] += len(e2) > 0; c["after 60 s", rule] += len(second_stage(e, e2, 60)) > 0
                if len(e): g["M"].add_day(*base[k])
            hm += [(h, len({s[0] for s in here}), len(here), k, *key, int(x)) for key, x in c.items()]
        # ---- what the quarantine level of the home finds, on the draws of the second gate
        for s, g in G.items():
            if s[1] != "out": continue
            S = Full(np.load(os.path.join(src, s[0] + ".npz")), "out"); base = home[s][0]; M, _ = commission(base[:K + J], 2); rg = np.random.default_rng(zlib.crc32((s[0] + "home").encode()))
            for key in att.keys:
                for _ in range(DRAWS):
                    k = int(rg.integers(K + J, S.nd)); w = att.seconds(key); B = S.slice(k, None)[1][:len(w)]
                    for rate in (1, .1, .01):
                        q = w if rate == 1 else att.thin(key, rate, rg); v = M.novelty(O.cells(T.mix(B, q, rg))); t = np.arange(len(w)); e = O.events(t, v, g["soft"])
                        own = e[e >= e[0] + 60] if len(e) else e; fo.append((h, s[0], key, k, rate, "own level", g["soft"], len(e) > 0, len(e) > 0, len(own) > 0))
                        for rule in HOMES: e2 = O.events(t, v, level[rule, s]); y = e2[e2 >= e[0] + 60] if len(e) else e2; fo.append((h, s[0], key, k, rate, rule, level[rule, s], len(e) > 0, len(e2) > 0, len(y) > 0))
    A = pd.DataFrame(at, columns="half device attack gate day seconds packets capped_s now now_cap cap_only".split() + [f"{a}{x}" for x in WAITS for a in ("quarantine_s_", "staged_", "staged_cap_")] + "capped_10% quarantined_10% capped_1% quarantined_1%".split())
    F = pd.DataFrame(fl, columns="half device direction gate day second interruptions blocked_s".split() + [f"{a}{x}" for x in WAITS for a in ("quarantines_", "offline_s_")]); H = pd.DataFrame(hm, columns="half devices streams day action rule quarantined".split())
    F.to_csv(f"table_staged_false_{name}.csv", index=False); A.to_csv(f"table_staged_attacks_{name}.csv.gz", index=False); H.to_csv(f"table_staged_home_{name}.csv", index=False)
    pd.DataFrame(fo, columns="half device attack day rate rule level capped at_once after_60".split()).to_csv(f"table_staged_found_{name}.csv.gz", index=False)


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4): sys.exit(__doc__)
    main(*sys.argv[1:])
