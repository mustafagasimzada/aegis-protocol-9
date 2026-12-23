#!/usr/bin/env python3
"""Self-test of cic_sessions.py and cic_eval.py on generated captures.   python test_cic.py EMPTY_FOLDER

30 idle and 14 active sessions of 70 minutes with five devices, in pcap and pcapng, in differently named folders. Part of the frames is recorded twice, as with two network cards.
1. Every second must equal a plain Python count of the frames that were generated, without the second copies.
2. The gate must act on the seconds that a second implementation (gateway_gate.py, second by second) names, on every judged session.
3. Planted: one device shows a new behaviour for two minutes in one judged session and for ten seconds in another. Exactly these must be found, and only the first may turn into a quarantine.
"""
import json, os, struct, subprocess as sp, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import cic_eval as V, cic_sessions as C, day_gate_online as O, gateway_gate as W
MACS = ["b0:09:da:3e:82:6c", "a4:cf:12:39:aa:f7", "a4:cf:12:03:99:78", "44:bb:3b:00:39:07", "0c:8c:24:0b:be:fb"]; GW = bytes.fromhex("c8d7197e0b15"); LEN = 4200


def one(path, t0, rg, ng, extra):
    """a session: every device sends pairs of packets at its own pace; extra: device, start and length in seconds of a new behaviour"""
    fr, want = [], {}
    for j, m in enumerate(MACS):
        a = bytes.fromhex(m.replace(":", "")); times = np.sort(rg.choice(LEN, LEN // (3 + 4 * j), replace=False))
        for s in times.tolist():
            for q in range(1 + int(rg.integers(0, 3))): fr.append((s + .1 + .05 * q + rg.random() * .01, a, j, 1, int(rg.integers(1, 4)), 60 + 10 * int(rg.integers(0, 4)), rg.random() < .1))
            if rg.random() < .5: fr.append((s + .5, a, j, 0, 1, 80, False))
        if extra and extra[0] == j:
            for s in range(extra[1], extra[1] + extra[2]): fr += [(s + .3 + i / 200, a, j, 1, i % 40, 1200, False) for i in range(90)]
    fr.sort(key=lambda x: x[0]); out = []
    for i, (t, a, j, o, peer, size, syn) in enumerate(fr):
        me, he = bytes([192, 168, 0, 10 + j]), bytes([52, 1, 1, peer]); src, dst = (me, he) if o else (he, me); ip = b"\x45\0" + struct.pack(">HHH", size, i & 65535, 0) + bytes([64, 6 if syn else 17, 0, 0]) + src + dst; f = (GW + a if o else a + GW) + b"\x08\0" + ip + bytes(13) + bytes([2 if syn else 16]) + bytes(6)
        us = int(round((t0 + t) * 1e6)); out.append((us, size + 14, f)); rg.random() < .5 and out.append((us + int(rg.integers(5, 4000)), size + 14, f)); w = want.setdefault((j, "out" if o else "in", us // 10 ** 6), [0, 0, set(), 0, []]); w[0] += 1; w[1] += size + 14; w[2].add(peer); w[3] += syn; w[4].append(us)
    out.sort(key=lambda x: x[0])
    with open(path, "wb") as h:
        if ng:
            b = lambda kind, body: struct.pack("<II", kind, 12 + len(body)) + body + struct.pack("<I", 12 + len(body)); h.write(b(0x0A0D0D0A, struct.pack("<IHHq", 0x1A2B3C4D, 1, 0, -1)) + b(1, struct.pack("<HHI", 1, 0, 0)) * 2)
            for i, (us, L, f) in enumerate(out): h.write(b(6, struct.pack("<IIIII", i % 2, us >> 32, us & 0xFFFFFFFF, len(f), L) + f + bytes(-len(f) % 4)))
        else: h.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 96, 1)); [h.write(struct.pack("<IIII", us // 10 ** 6, us % 10 ** 6, len(f), L) + f) for us, L, f in out]
    return want


if __name__ == "__main__":
    if len(sys.argv) != 2: sys.exit(__doc__)
    w = os.path.abspath(sys.argv[1]); src = os.path.join(w, "CIC"); rg = np.random.default_rng(8); want, names = {}, []; days = pd.date_range("2021-11-02", periods=30)
    for i, d in enumerate(days):
        for kind in ("Idle", "Active")[:2 if i < 14 else 1]:
            r = os.path.join(src, "1-" + kind, f"{d:%Y_%m_%d}_{kind}" if i % 2 else ""); os.makedirs(r, exist_ok=True); ng = i % 3 == 0; p = os.path.join(r, f"{d:%Y_%m_%d}_{kind}" + (".pcapng" if ng else ".pcap")); extra = (1, 1000, 120) if kind == "Idle" and i == 22 else (2, 900, 10) if kind == "Idle" and i == 25 else None
            want[kind[0] + f"{d:%y%m%d}"] = one(p, int(d.timestamp()) + 72000 + (43200 if kind == "Active" else 0), rg, ng, extra)
    os.makedirs(os.path.join(src, "6-Attacks", "Flood")); open(os.path.join(src, "6-Attacks", "Flood", "2021_11_30_idle.pcap"), "wb").write(b"x"); open(os.path.join(src, "readme.pcap"), "wb").write(b"x")
    a = sp.run([sys.executable, "-B", os.path.join(HERE, "cic_sessions.py"), src], cwd=w, capture_output=True, text=True); print(a.stdout[-900:], a.stderr[-2000:]); ok = "30 idle and 14 active" in a.stdout and "2 capture files" in a.stdout and "NOT READ" not in a.stdout
    pd.DataFrame(dict(name=[f"device{j}" for j in range(5)] + ["absent"], mac=MACS + ["00:00:00:00:00:01"])).to_csv(os.path.join(w, "cic_devices.csv"), index=False); Z, mac = V.load(w); n = 0
    for s, q in want.items():
        z = Z[s]; seen = set()
        for j, m in enumerate(MACS):
            for d in ("out", "in"):
                k = m.replace(":", "") + f"|{d}|"
                for t, x, g in zip(z[k + "t"].tolist(), z[k + "X"].tolist(), z[k + "gap"].tolist()): v = q[j, d, t]; seen.add((j, d, t)); ok &= x == [v[0], v[1], len(v[2]), v[3]] and abs(g - ((max(v[4]) - min(v[4])) / 1e6 / (v[0] - 1) if v[0] > 1 else 0)) < 1e-4
        ok &= seen == set(q); n += len(seen)
    print("seconds compared:", n, "ok" if ok else "WRONG"); names = V.usable(Z, "I"); S = V.enter(Z, names, mac, V.K); ok &= len(names) == 30 and len(S) == 10; m = 0
    for (dev, d), s in S.items():                                             # the class for the gateway, one second after the other
        q = V.Gate(s.day[:19], 2, (5, 5), "verified"); M = O.Memory(); [M.add_day(*x) for x in s.day[:19]]; g = W.GatewayGate(M, mode="verified"); g.L = q.L
        for k in range(19, 30):
            t, F = s.F[k]; row = dict(zip(t.tolist(), O.cells(F))); got = []
            for u in range(s.D[k]): g.second(row.get(u, np.zeros(6, np.int64))) and len(g.hits) >= 5 and g.hits[-1] == u and got.append(u)
            e = q.night(s.day[k]); ok &= got == e.tolist(); g.k = O.DAY; g.end_of_day("release" if len(e) else None); m += 1
    print("sessions compared with gateway_gate.py:", m, "ok" if ok else "WRONG"); V.main(w, os.path.join(w, "tables")); F = pd.read_csv(os.path.join(w, "tables", "false_nights.csv")); x = F[(F.gate == V.NEW) & (F.part == "idle") & (F.actions > 0)]; print(x)
    hit = {(r.device, r.session): r.quarantines for r in x[x.direction == "out"].itertuples()}; ok &= hit.get(("device1", "I211124")) == 1 and hit.get(("device2", "I211127")) == 0; print("ALL GOOD" if ok else "FAILED"); sys.exit(not ok)
