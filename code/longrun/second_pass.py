#!/usr/bin/env python3
"""Second pass over the complete traces of UNSW-IoTraffic: learned detectors, and who the devices talk to.

    pip install numpy scipy numba pandas scikit-learn
    python second_pass.py pcaps.zip            (or the folder with the .pcap files)

1. Checks that the traces, the time axis and the features are exactly those of the published run (../../data/unsw_days_1.zip).
2. Trains the detectors of detectors.py on the commissioning time of each stream. Counts days with a false alarm and attacks found,
   with their usual thresholds and with the day as the unit.
3. Writes which remote endpoints are new on which day and second. Endpoints appear as numbers, not as addresses. The test half goes
   into a file of its own, which stays closed until a new gate is fixed on the development half.
Writes second_pass/ and at the end second_pass_*.zip. A finished device is skipped when the script is started again.
Needs about 4 GB of free memory for the largest device.
"""
import io, json, os, pickle, sys, time, zipfile
import numpy as np, pandas as pd
from numba import njit
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_unsw as U, day_gate_online as O, attacks as T, detectors as D
from peers import endpoints
DAY, K, OUT, DATA = 86400, 9, "second_pass", os.path.join(HERE, "..", "..", "data"); RATES = (1, .1, .01)
NONE = (np.zeros((0, 6), np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64))


# ---------------------------------------------------------------- packets with their remote endpoint
@njit(cache=True)
def _hash(b, o, n):
    h = np.uint64(14695981039346656037)
    for i in range(n): h = (h ^ np.uint64(b[o + i])) * np.uint64(1099511628211)
    return h ^ (h >> np.uint64(29))


@njit(cache=True)
def _i(b, o, n):
    v = np.int64(0)
    for k in range(n): v = v << 8 | np.int64(b[o + k])
    return v


@njit(cache=True)
def _low(b, t): return min(_i(b, t, 2), _i(b, t + 2, 2))


@njit(cache=True)
def _peer(b, o, cap, mac):
    """remote endpoint of a frame: address (IPv4 as it is; IPv6 as hashes of its /32, its /48 and the whole in 24, 20 and 20 bits),
    and scope << 24 | IPv6 << 26 | protocol << 16 | the lower of the two ports. Scope: 0 global, 1 local, 2 multicast, 3 not IP."""
    out = True
    for i in range(6): out &= b[o + 6 + i] == mac[i]
    et = _i(b, o + 12, 2); p = o + 14; end = o + cap; port = np.int64(0)
    if et == 0x8100 and cap >= 18: et = _i(b, o + 16, 2); p += 4
    if et == 0x0800 and p + 20 <= end:
        q = p + 16 if out else p + 12; x, y = _i(b, q, 1), _i(b, q + 1, 1); pr = _i(b, p + 9, 1); t = p + (_i(b, p, 1) & 15) * 4
        sc = 2 if x >= 224 else 1 if x in (0, 10, 127) or (x == 172 and 16 <= y < 32) or (x == 192 and y == 168) or (x == 169 and y == 254) else 0
        if _i(b, p + 6, 2) & 0x1FFF == 0:                                 # not a later fragment
            if pr in (6, 17) and t + 4 <= end: port = _low(b, t)
            elif pr == 1 and t < end: port = _i(b, t, 1)
        return np.uint64(_i(b, q, 4)), np.uint32(sc << 24 | pr << 16 | port)
    if et == 0x86DD and p + 40 <= end:
        q = p + 24 if out else p + 8; x, y = _i(b, q, 1), _i(b, q + 1, 1); pr = _i(b, p + 6, 1); t = p + 40
        sc = 2 if x == 255 else 1 if (x & 254) == 252 or (x == 254 and (y & 192) == 128) else 0
        six = (_hash(b, q, 4) & np.uint64(0xFFFFFF)) << np.uint64(40) | (_hash(b, q, 6) & np.uint64(0xFFFFF)) << np.uint64(20) | (_hash(b, q, 16) & np.uint64(0xFFFFF))
        if pr in (6, 17) and t + 4 <= end: port = _low(b, t)
        elif pr == 58 and t < end: port = _i(b, t, 1)
        return six, np.uint32(1 << 26 | sc << 24 | pr << 16 | port)
    if et == 0x0806 and p + 28 <= end: return np.uint64(_i(b, p + 24 if out else p + 14, 4)), np.uint32(3 << 24 | et)      # ARP: the other host's address
    return np.uint64(0), np.uint32(3 << 24 | et)


@njit(cache=True)
def _walk(b, n, ng, big, unit, mac, ts, ln, di, ad, sy, ep, sv, ky):
    """as parse_pcap and parse_ng of run_unsw.py, plus the endpoint and a 64-bit key of it"""
    o = 0; k = 0
    while True:
        if ng:
            if o + 12 > n: break
            t = U._u(b, o, 4, big); L = U._u(b, o + 4, 4, big)
            if L < 12 or o + L > n: break
            f = o + 28; cap = U._u(b, o + 20, 4, big) if t == 6 else 0; nxt = o + L; use = t == 6
        else:
            if o + 16 > n: break
            cap = U._u(b, o + 8, 4, big)
            if o + 16 + cap > n: break
            f = o + 16; nxt = f + cap; use = True
        if use:
            d, h, s = U._frame(b, f, cap, mac)
            if d >= 0:
                ts[k] = (U._u(b, o + 12, 4, big) * 4294967296.0 + U._u(b, o + 16, 4, big)) * unit if ng else U._u(b, o, 4, big) + U._u(b, o + 4, 4, big) * unit
                ln[k] = U._u(b, o + 24, 4, big) if ng else U._u(b, o + 12, 4, big); di[k] = d; ad[k] = h; sy[k] = s; ep[k], sv[k] = _peer(b, f, cap, mac)
                x = ep[k] * np.uint64(0x9E3779B97F4A7C15); x ^= x >> np.uint64(32); x = (x ^ np.uint64(sv[k])) * np.uint64(0xD6E8FEB86659FD93); ky[k] = x ^ (x >> np.uint64(32)); k += 1
        o = nxt
    return k, o


def head_of(fh):
    """format of a capture file and the address of its device, by the code of run_unsw.py (which reads the head and then all of it)"""
    class Stop(Exception): pass

    class Peek:
        def __init__(s): s.head = fh.read(1 << 22); s.first = True
        def read(s, n):
            if not s.first: raise Stop
            s.first = False; return s.head
    p = Peek(); got = {}; old = U.device_mac

    def keep(frames): r = old(frames); got["mac"] = r[0]; return r
    U.device_mac = keep
    try: U.read_trace(p)
    except Stop: pass
    finally: U.device_mac = old
    h = p.head; ng = h[:4] == b"\x0a\x0d\x0d\x0a"
    if ng:
        big = h[8:12] == b"\x1a\x2b\x3c\x4d"; e = "big" if big else "little"; unit, o, seen = 1e-6, 0, 0; i = lambda a, n: int.from_bytes(h[a:a + n], e)
        while o + 12 <= len(h) and seen < 3000:                            # time unit of the first interfaces, as run_unsw.py reads it
            t, L = i(o, 4), i(o + 4, 4)
            if L < 12 or o + L > len(h): break
            if t == 1:
                q = o + 16
                while q + 4 <= o + L - 4:
                    c, l = i(q, 2), i(q + 2, 2)
                    if c == 0: break
                    if c == 9: r = h[q + 4]; unit = 2.0 ** -(r & 127) if r & 128 else 10.0 ** -r
                    q += 4 + (l + 3) // 4 * 4
            seen += t == 6; o += L
        return h, 0, True, big, unit, got["mac"]
    big = h[:4] in (b"\xa1\xb2\xc3\xd4", b"\xa1\xb2\x3c\x4d"); nano = h[:4] in (b"\x4d\x3c\xb2\xa1", b"\xa1\xb2\x3c\x4d"); return h, 24, False, big, 1e-9 if nano else 1e-6, got["mac"]


def read(fh):
    """packets sorted by time: time, length, direction, address hash, SYN, number of the endpoint; and the endpoints"""
    head, start, ng, big, unit, mac = head_of(fh); m = np.frombuffer(mac, np.uint8).copy(); rest = head[start:]; parts, num, ends = [], {}, []
    while True:
        more = fh.read(1 << 26); buf = rest + more
        if not buf: break
        b = np.frombuffer(buf, np.uint8); k = len(b) // 24 + 1; a = (np.empty(k), np.empty(k, np.int32), np.empty(k, np.int8), np.empty(k, np.int64), np.empty(k, np.int8), np.empty(k, np.uint64), np.empty(k, np.uint32), np.empty(k, np.uint64)); got, used = _walk(b, len(b), ng, big, unit, m, *a)
        u, i, inv = np.unique(a[7][:got], return_index=True, return_inverse=True); ids = np.empty(len(u), np.int32)
        for j, (key, q) in enumerate(zip(u.tolist(), i.tolist())):
            if key not in num: num[key] = len(ends); ends.append((int(a[5][q]), int(a[6][q])))
            ids[j] = num[key]
        parts.append([x[:got].copy() for x in a[:5]] + [ids[inv.ravel()]]); rest = buf[used:]
        if not more: break
    P = [np.concatenate(x) for x in zip(*parts)]
    if (np.diff(P[0]) < 0).any(): o = np.argsort(P[0], kind="stable"); P = [x[o] for x in P]
    return P, np.array([e[0] for e in ends], np.uint64), np.array([e[1] for e in ends], np.uint32)


def levels(ep, sv):
    """numbers for the endpoint without its port: whole address, /24 (IPv6: /48), /16 (/32); local, multicast and non-IP peers stay whole"""
    six = (sv >> 26 & 1).astype(bool); sc = (sv >> 24 & 3).astype(np.int8); whole = sc != 0; tag = np.where(six, np.uint64(1) << np.uint64(63), np.uint64(0)); e = ep.copy(); arp = sc == 3
    cut = lambda a, b: np.where(whole, e, np.where(six, e >> np.uint64(b), e >> np.uint64(a))); out = {}
    for n, v in (("full", e), ("p24", cut(8, 20)), ("p16", cut(16, 40))): out[n] = np.unique(np.c_[v ^ tag, sc.astype(np.uint64)], axis=0, return_inverse=True)[1].ravel().astype(np.int32)
    return dict(out, scope=sc, proto=np.where(arp, 0, sv >> 16 & 255).astype(np.uint8), port=(sv & 65535).astype(np.uint16), v6=six)


# ---------------------------------------------------------------- one stream
def same_as_published(z, d, t, F, nd):
    """True if every day record of the published run comes out again, bit for bit"""
    if f"{d}_n" not in z.files or len(z[f"{d}_n"]) != nd: return False
    M, A = O.Memory(), None; cut = np.searchsorted(t, np.arange(nd + 1) * DAY); C, W = np.r_[0, np.cumsum(z[f"{d}_n"])], np.r_[0, np.cumsum(z[f"{d}_m"])]
    for k in range(nd):
        if k == K: A = M.copy()
        a, b = cut[k], cut[k + 1]; day = O.reduce_day((M if k < K else A).id, t[a:b], F[a:b]) if b > a else NONE
        if len(day[0]) != C[k + 1] - C[k] or len(day[1]) != W[k + 1] - W[k] or (day[0] != z[f"{d}_cells"][C[k]:C[k + 1]]).any() or (day[1] != z[f"{d}_t"][W[k]:W[k + 1]]).any() or (day[2] != z[f"{d}_w"][W[k]:W[k + 1]]).any(): return False
        if d == "out":
            H = z["out_background"].shape[1]; s = k * DAY + int(z["out_start"][k]); B = np.zeros((H, 7)); u, v = np.searchsorted(t, [s, s + H]); B[t[u:v] - s] = F[u:v]
            if (B.astype(np.float16) != z["out_background"][k]).any(): return False
        M.add_day(*day)
    return True


def pick(n, m, rg): return np.arange(n) if n <= m else np.sort(rg.choice(n, m, replace=False))


def detectors(name, d, sec, F, m0, nd, z, trials, A):
    """false-alarm days and attacks found by the learned detectors. Usual way: trained on the first 24 hours and six commissioning days,
    threshold from the last three. Day as the unit: trained on the first 24 hours, level = largest day value so far."""
    rows, hits = [], []; t = sec - m0; F = F.astype(float); pre = t < 0; day = np.where(pre, -1, t // DAY); mon = nd - K; live = (day >= K) & (day < nd); cut = np.searchsorted(t, np.arange(nd + 1) * DAY)
    for Det in D.ALL:
        rg = np.random.default_rng(7); big = np.flatnonzero(day < K - 3); hold = np.flatnonzero((day >= K - 3) & (day < K)); early = np.flatnonzero(pre)
        if len(big) < 50 or len(hold) < 20 or len(early) < 50: rows.append((name, d, Det.name, "too little traffic", mon, np.nan, np.nan, np.nan)); continue
        a = Det().fit(F[big[pick(len(big), 50000, rg)]]); th, w = D.usual(Det.name, a.score(F[hold])); zl = a.score(F[live]); tl = t[live]; al = tl[D.vote(zl > th, w)]; one = f"usual threshold, vote {w}" if w > 1 else "usual threshold"
        def count(rule, e):
            e = np.asarray(e, np.int64); s, l = O.blocks(e); rows.append((name, d, Det.name, rule, mon, len(np.unique(e // DAY)), len(l), int(l.sum())))
        count("usual threshold", al); five = O.events(tl, zl, th); count("usual threshold, 5 consecutive", five)
        b = Det().fit(F[early[pick(len(early), 50000, rg)]]); y = np.array([O.level(t[u:v] - k * DAY, b.score(F[u:v])) if v > u else 0.0 for k, (u, v) in enumerate(zip(cut[:-1], cut[1:]))]); L = np.r_[0, np.maximum.accumulate(y)]; e = []
        for k in range(K, nd):
            if y[k] > L[k]: u, v = cut[k], cut[k + 1]; e += list(O.events(t[u:v], b.score(F[u:v]), L[k]))
        count("day as the unit", e)
        for q in trials:
            B = z["out_background"][q.day].astype(float)[:A.H[q.key]]; r0 = np.random.default_rng([41, q.day, q.n])
            for r in RATES:
                X = T.mix(B, A.thin(q.key, r, r0), r0); on = np.flatnonzero(X[:, 0] > 0); sa, sb = a.score(X[on]), b.score(X[on]); f = lambda e: float(e[0] + 1) if len(e) else np.inf
                # before the attack the last w seconds with traffic were healthy
                hits.append((name, q.day, *q.key.split("|"), r, Det.name, f(on[D.vote(np.r_[np.zeros(w, bool), sa > th], w)[w:]]), f(O.events(on, sa, th)), f(O.events(on, sb, L[q.day]))))
    return rows, hits


def main(src):
    os.makedirs(OUT, exist_ok=True); half = json.load(open(os.path.join(DATA, "split.json"))); half = {n: h for h, v in half.items() for n in v}; A = T.Attacks(); Z0 = zipfile.ZipFile(os.path.join(DATA, "unsw_days_1.zip")); tr = pd.read_csv(os.path.join(HERE, "..", "..", "results", "full", "table_attack_trials.csv.gz"), usecols="device day source attack rate".split()); tr = tr[tr.rate == 1].reset_index(drop=True); tr["key"] = tr.source + "|" + tr.attack; tr["n"] = tr.index; ok = lambda f: f.lower().endswith((".pcap", ".pcapng", ".cap")) and not os.path.basename(f).startswith("._")
    if os.path.isdir(src): files = [os.path.join(r, f) for r, _, fs in os.walk(src) for f in fs if ok(f)]; opener = lambda p: open(p, "rb")
    else: Z = zipfile.ZipFile(src); files = [i.filename for i in Z.infolist() if ok(i.filename)]; opener = Z.open
    files.sort(key=os.path.basename); print(len(files), "traces")
    for i, p in enumerate(files, 1):
        name = os.path.splitext(os.path.basename(p))[0].split("_")[0]; dst = os.path.join(OUT, name + ".done")
        if os.path.exists(dst): print(f"[{i}/{len(files)}] {name}: done before"); continue
        if name not in half: print(f"[{i}/{len(files)}] {name}: not one of the 27 devices, skipped"); continue
        t0 = time.time(); print(f"[{i}/{len(files)}] {name} ...", end=" ", flush=True)
        with opener(p) as fh: (ts, ln, di, ad, sy, en), ep, sv = read(fh)
        npk = len(ts); ts = ts - np.floor(ts[0]); fl = np.floor(ts).astype(np.int64); sec = np.unique(fl); g = np.flatnonzero(np.diff(sec) > U.OFF); a = np.r_[sec[0], sec[g + 1]]; b = np.r_[sec[g], sec[-1]] + 1; off = np.r_[0, np.cumsum(b - a)]; total = int(off[-1]); m0 = U.FIT + U.PILOT + U.GAP + U.CAL + U.GAP; nd = (total - m0) // DAY; arr = {"ends_" + k: v for k, v in levels(ep, sv).items()}; res = dict(rows=[], hits=[], same={}, packets=npk, days=int(max(nd, 0))); f = name + ".npz"; z = np.load(io.BytesIO(Z0.read(f))) if f in Z0.namelist() else None
        for d, v in (("out", 1), ("in", 0)):
            w = di == v
            if nd < 1 or w.sum() < 2 or total < m0 + DAY: continue
            u, X = U.windows(ts[w], ln[w], ad[w], sy[w]); j = np.searchsorted(a, u, "right") - 1; pos = off[j] + u - a[j]; F = U.phi(X); del X; q = np.searchsorted(pos, m0); res["same"][d] = z is not None and same_as_published(z, d, pos[q:] - m0, F[q:].astype(np.float32).astype(float), nd)
            j = np.searchsorted(a, fl[w], "right") - 1; arr.update({f"{d}_{k}": x for k, x in endpoints(off[j] + fl[w] - a[j], en[w], m0, nd).items()})
            if nd > K: r, h = detectors(name, d, pos, F, m0, nd, z, list(tr[tr.device == name].itertuples()) if d == "out" and res["same"][d] else [], A); res["rows"] += r; res["hits"] += h
            del F
        np.savez_compressed(os.path.join(OUT, f), **arr)
        with open(dst + ".tmp", "wb") as h: pickle.dump(res, h)
        os.replace(dst + ".tmp", dst); print(f"{npk:,} packets, {res['days']} days, same as published: {res['same'] or 'too short'} ({time.time() - t0:.0f} s)", flush=True)
    R = {f[:-5]: pickle.load(open(os.path.join(OUT, f), "rb")) for f in sorted(os.listdir(OUT)) if f.endswith(".done")}
    C = pd.DataFrame([(half[n], *r) for n, x in R.items() for r in x["rows"]], columns="half device direction detector rule days false_days interruptions blocked_s".split()); H = pd.DataFrame([(half[n], *r) for n, x in R.items() for r in x["hits"]], columns="half device day source attack rate detector usual usual_5 day_unit".split()); C.to_csv(os.path.join(OUT, "table_detectors_false.csv"), index=False); H.to_csv(os.path.join(OUT, "table_detectors_attacks.csv.gz"), index=False, float_format="%.6g"); S = {n: dict(same=x["same"], packets=x["packets"], days=x["days"]) for n, x in R.items()}; json.dump(S, open(os.path.join(OUT, "check.json"), "w"), indent=1)
    if len(C): print("\nhealthy days with a false alarm, all streams\n" + C.groupby(["half", "detector", "rule"], sort=False)[["days", "false_days", "interruptions"]].sum().to_string())
    if len(H): print("\nattacks found (%)\n" + H.groupby(["half", "detector", "rate"], sort=False)[["usual", "usual_5", "day_unit"]].agg(lambda v: round(100 * np.isfinite(v).mean(), 1)).to_string())
    bad = [f"{n} {d}" for n, x in S.items() for d, v in x["same"].items() if not v]; print(f"\n{len(R)} of 27 devices. Streams that differ from the published run: {', '.join(bad) or 'none'}")
    out = []
    for tag, fs in [("tables", ["table_detectors_false.csv", "table_detectors_attacks.csv.gz", "check.json"])] + [(h, [n + ".npz" for n in R if half[n] == h]) for h in ("development", "test")]:
        n, size, zz = 0, 1e18, None
        for f in fs:
            b = os.path.getsize(os.path.join(OUT, f))
            if size + b > 24e6:
                if zz: zz.close()
                n += 1; size = 0; out.append(os.path.abspath(f"second_pass_{tag}_{n}.zip")); zz = zipfile.ZipFile(out[-1], "w", zipfile.ZIP_DEFLATED)
            zz.write(os.path.join(OUT, f), f); size += b
        if zz: zz.close()
    print("\nSend back:"); [print("  ", o, f"{os.path.getsize(o) / 1e6:.1f} MB") for o in out]


if __name__ == "__main__":
    if len(sys.argv) != 2: sys.exit(__doc__)
    main(sys.argv[1])
