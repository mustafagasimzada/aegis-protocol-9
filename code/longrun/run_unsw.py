#!/usr/bin/env python3
"""Long benign record: the gates of the article on UNSW-IoTraffic (27 devices), following PROTOCOL-2.md.

    pip install numpy scipy numba
    python run_unsw.py pcaps.zip          (or a folder with the .pcap files)

Reads the packet traces straight from the archive, writes only small result files to ./unsw_out/ and keeps
no packet contents and no addresses. A device that is already in unsw_out is skipped, so an interrupted run goes on
where it stopped. Needs about 4 GB of free memory for the largest device.
"""
import hashlib, json, os, struct, sys, time, zipfile
from math import comb
import numpy as np
from scipy.stats import beta
try:
    from numba import njit
except ImportError:
    sys.exit("numba is missing:  pip install numpy scipy numba")

OUT = "unsw_out"
DAY, HOUR = 86400, 3600
A = 864000.0                                   # 0.1 expected false actions per day
FIT, PILOT, CAL, GAP = 2 * HOUR, 6 * HOUR, 16 * HOUR, 83
LANES = np.array([7, 11, 23, 41, 83])
OFF = HOUR                                     # silence longer than this: device or capture off
BLOCK = 600                                    # seconds blocked per action


# ---------------------------------------------------------------- packets
@njit(cache=True)
def _u(b, o, n, big):
    v = 0
    for i in range(n):
        v = (v << 8) | b[o + i] if big else v | (int(b[o + i]) << (8 * i))
    return v


@njit(cache=True)
def _frame(b, o, cap, mac):
    """direction (1 sent by the device, 0 received, -1 neither), hash of the remote address, SYN flag"""
    if cap < 14: return -1, 0, 0
    s = d = True
    for i in range(6):
        d &= b[o + i] == mac[i]; s &= b[o + 6 + i] == mac[i]
    if not (s or d): return -1, 0, 0
    et = b[o + 12] << 8 | b[o + 13]; p = o + 14
    if et == 0x8100 and cap >= 18: et = b[o + 16] << 8 | b[o + 17]; p += 4
    h = 0; syn = 0; end = o + cap
    if et == 0x0800 and p + 20 <= end:
        q = p + 16 if s else p + 12
        h = 1
        for i in range(4): h = (h * 257 + b[q + i]) & 0xFFFFFFFF
        t = p + (b[p] & 15) * 4
        if b[p + 9] == 6 and t + 14 <= end and b[t + 13] & 2: syn = 1
    elif et == 0x86DD and p + 40 <= end:
        q = p + 24 if s else p + 8
        h = 2
        for i in range(16): h = (h * 257 + b[q + i]) & 0xFFFFFFFF
        if b[p + 6] == 6 and p + 54 <= end and b[p + 53] & 2: syn = 1
    return (1 if s else 0), h, syn


@njit(cache=True)
def parse_pcap(b, n, big, nano, mac, ts, ln, di, ad, sy):
    """classic pcap records in b[:n]; returns packets stored, bytes used"""
    o = 0; k = 0
    while o + 16 <= n:
        cap = _u(b, o + 8, 4, big)
        if o + 16 + cap > n: break
        d, h, s = _frame(b, o + 16, cap, mac)
        if d >= 0:
            ts[k] = _u(b, o, 4, big) + _u(b, o + 4, 4, big) * (1e-9 if nano else 1e-6)
            ln[k] = _u(b, o + 12, 4, big); di[k] = d; ad[k] = h; sy[k] = s; k += 1
        o += 16 + cap
    return k, o


@njit(cache=True)
def parse_ng(b, n, big, unit, mac, ts, ln, di, ad, sy):
    """enhanced packet blocks of pcapng, one time unit for all interfaces"""
    o = 0; k = 0
    while o + 12 <= n:
        t = _u(b, o, 4, big); L = _u(b, o + 4, 4, big)
        if L < 12 or o + L > n: break
        if t == 6:
            cap = _u(b, o + 20, 4, big); d, h, s = _frame(b, o + 28, cap, mac)
            if d >= 0:
                ts[k] = (_u(b, o + 12, 4, big) * 4294967296.0 + _u(b, o + 16, 4, big)) * unit
                ln[k] = _u(b, o + 24, 4, big); di[k] = d; ad[k] = h; sy[k] = s; k += 1
        o += L
    return k, o


def device_mac(frames):
    """the protected device: present in nearly every frame, and sender of the fewest IPv4 source addresses.
    The gateway is present in nearly every frame too, but forwards packets of many remote hosts."""
    c = {}; ip = {}
    for f in frames:
        for m in {f[:6], f[6:12]}:
            if not m[0] & 1: c[m] = c.get(m, 0) + 1
        if f[12:14] == b"\x08\x00" and len(f) >= 34 and f[26:30] != b"\0\0\0\0": ip.setdefault(f[6:12], set()).add(f[26:30])
    top = max(c.values()); cand = sorted((len(ip.get(m, ())) or 10 ** 6, -n, m) for m, n in c.items() if n >= .8 * top); m = cand[0][2]
    return m, c[m] / len(frames), len(ip.get(m, ())), (cand[1][0] if len(cand) > 1 else 0)


def read_trace(fh):
    """packet times, lengths, directions, address hashes, SYN flags of one capture file"""
    head = fh.read(1 << 22); magic = head[:4]; ng = magic == b"\x0a\x0d\x0d\x0a"
    if ng:
        big = head[8:12] == b"\x1a\x2b\x3c\x4d"; e = ">" if big else "<"; unit = 1e-6; frames = []; o = 0
        while o + 12 <= len(head) and len(frames) < 3000:
            t, L = struct.unpack_from(e + "II", head, o)
            if L < 12 or o + L > len(head): break
            if t == 1:
                p = o + 16
                while p + 4 <= o + L - 4:
                    c, l = struct.unpack_from(e + "HH", head, p)
                    if c == 0: break
                    if c == 9: r = head[p + 4]; unit = 2.0 ** -(r & 127) if r & 128 else 10.0 ** -r
                    p += 4 + (l + 3) // 4 * 4
            if t == 6: c = struct.unpack_from(e + "I", head, o + 20)[0]; frames.append(head[o + 28:o + 28 + c])
            o += L
        start = 0
    else:
        kind = {b"\xd4\xc3\xb2\xa1": (False, False), b"\xa1\xb2\xc3\xd4": (True, False), b"\x4d\x3c\xb2\xa1": (False, True), b"\xa1\xb2\x3c\x4d": (True, True)}.get(magic)
        if kind is None: raise ValueError(f"not a capture file: {magic!r}")
        big, nano = kind; e = ">" if big else "<"
        if struct.unpack_from(e + "I", head, 20)[0] & 0xFFFF != 1: raise ValueError("link type is not Ethernet")
        frames = []; o = start = 24
        while o + 16 <= len(head) and len(frames) < 3000:
            c = struct.unpack_from(e + "I", head, o + 8)[0]; frames.append(head[o + 16:o + 16 + c]); o += 16 + c
    frames = [f for f in frames if len(f) >= 14]
    mac, share, n1, n2 = device_mac(frames); m = np.frombuffer(mac, np.uint8).copy()
    parts = []; rest = head[start:]
    while True:
        more = fh.read(1 << 26); buf = rest + more
        if not buf: break
        b = np.frombuffer(buf, np.uint8); n = len(b); k = n // 24 + 1
        a = (np.empty(k), np.empty(k, np.int32), np.empty(k, np.int8), np.empty(k, np.int64), np.empty(k, np.int8))
        got, used = parse_ng(b, n, big, unit, m, *a) if ng else parse_pcap(b, n, big, nano, m, *a)
        parts.append([x[:got].copy() for x in a]); rest = buf[used:]
        if not more: break
    return [np.concatenate(x) for x in zip(*parts)], dict(mac_share=share, own_sources=n1, other_sources=n2, mac_id=hashlib.sha256(mac).hexdigest()[:10], unread_bytes=len(rest))


# ---------------------------------------------------------------- one-second windows
def windows(ts, ln, ad, sy):
    """seven features of every second that holds a packet; ts sorted, relative to the first second"""
    s = np.floor(ts).astype(np.int64); u, i, c = np.unique(s, return_index=True, return_counts=True)
    by = np.add.reduceat(ln.astype(float), i); syn = np.add.reduceat(sy.astype(float), i)
    span = ts[i + c - 1] - ts[i]; ia = np.where(c > 1, span / np.maximum(c - 1, 1), 0.0)
    key = np.lexsort((ad, s)); ss, aa = s[key], ad[key]; new = np.ones(len(ss), bool); new[1:] = (ss[1:] != ss[:-1]) | (aa[1:] != aa[:-1])
    new &= aa != 0; d = np.bincount(np.searchsorted(u, ss[new]), minlength=len(u)).astype(float)
    return u, np.c_[c, by, by / c, ia, c, d, syn / c]


def phi(X):
    Y = np.log1p(X * np.array([1, 1, 1, 1e3, 1, 1, 1])); Y[:, 6] = X[:, 6]; return Y


def scores(pos, Y, T, a):
    """deviation score of the observed seconds a..T-1, fitted on the first FIT seconds after a; idle seconds have zero features"""
    lo, hi = np.searchsorted(pos, [a, a + FIT]); F = np.zeros((FIT, 7)); F[pos[lo:hi] - a] = Y[lo:hi]
    mu = np.median(F, 0); sd = 1.4826 * np.median(np.abs(F - mu), 0) + 0.05
    z = np.full(T - a, np.sqrt((((0 - mu) / sd) ** 2).mean()), np.float64); h2 = np.searchsorted(pos, T)
    z[pos[lo:h2] - a] = np.sqrt((((Y[lo:h2] - mu) / sd) ** 2).mean(1)); return z


# ---------------------------------------------------------------- rules; `first[t]` marks a restart after an interruption
@njit(cache=True)
def gate(hit, first, B, e0, e1, A):
    M = np.zeros(B); o = []; k = 0
    for t in range(len(hit)):
        if first[t]: M[:] = 0; k = 0
        b = k % B; k += 1; m = (M[b] + 1) * (e1 if hit[t] else e0)
        if m >= A: o.append(t); m = 0.0
        M[b] = m
    return o


@njit(cache=True)
def scan(hit, first, B, K, L):
    H = np.full((B, K), -10 ** 12); o = []; k = 0
    for t in range(len(hit)):
        if first[t]: H[:] = -10 ** 12; k = 0
        if hit[t]:
            b = k % B
            for i in range(K - 1): H[b, i] = H[b, i + 1]
            H[b, K - 1] = k
            if H[b, 0] > k - L * B: o.append(t); H[b] = -10 ** 12
        k += 1
    return o


@njit(cache=True)
def consecutive(hit, first, K):
    c = 0; o = []
    for t in range(len(hit)):
        c = 0 if first[t] or not hit[t] else c + 1
        if first[t] and hit[t]: c = 1
        if c >= K: o.append(t); c = 0
    return o


@njit(cache=True)
def martingale(p, first, A):
    eps = np.linspace(.05, .95, 19); M = np.zeros(19); o = []
    for t in range(len(p)):
        if first[t]: M[:] = 0
        s = 0.0; l = np.log(p[t])
        for i in range(19): M[i] = (M[i] + 1) * eps[i] * np.exp((eps[i] - 1) * l); s += M[i]
        if s / 19 >= A: o.append(t); M[:] = 0
    return o


def threshold(cal, B, r=2): return max(np.partition(cal[b::B], -r)[-r] for b in range(B))
def bound(n, B, r=2): return float(beta.ppf(.95, r, n // B - r + 1))
def factors(q): lam = (.95 - q) / (1 - q); return 1 - lam, 1 - lam + lam / q


@njit(cache=True)
def pairs(pos, M):
    h = np.zeros(M)
    for i in range(len(pos)):
        j = i + 1
        while j < len(pos) and pos[j] - pos[i] < M: h[pos[j] - pos[i]] += 1; j += 1
    return h


def dependence(p):
    n = len(p); u = np.sort(p)[int(n * .99)]; pos = np.flatnonzero(p > u); r = len(pos) / n; h = pairs(pos, 6 * int(LANES[-1]) + 1); o = []
    for B in LANES:
        l = np.arange(B, 2 * B); m = B * np.arange(1, 7)
        o.append((h[l].sum() / ((n - l) * r * r).sum(), h[m].sum() / ((n - m) * r * r).sum()) if r else (9e9, 9e9))
    return np.array(o)


def scan_design(q, B):
    for K in range(2, 12):
        L = K
        if A * comb(L - 1, K - 1) * q ** K > 1: continue
        while A * comb(L, K - 1) * q ** K <= 1 and L < 5000: L += 1
        return K, L


def blocked(o, n):
    b = np.zeros(n + BLOCK + 2, np.int32)
    for t in o: b[t + 1] += 1; b[t + 1 + BLOCK] -= 1
    return int((np.cumsum(b)[:n] > 0).sum())


def apply_rules(z, first, end):
    """z starts with the fit; monitors z[m0:end]. Returns {rule: actions}, details"""
    p0 = FIT; c0 = p0 + PILOT + GAP; m0 = c0 + CAL + GAP; dep = dependence(z[p0:p0 + PILOT]); ok = (dep <= 2).all(1); own = int(LANES[ok.argmax()]) if ok.any() else 0
    full, late, x = z[p0:c0 + CAL], z[c0:c0 + CAL], z[m0:end]; f = first[m0:end].copy()
    if len(f): f[0] = True
    R = {}; info = dict(own_lanes=own, dep=dep.round(3).tolist())
    for name, cal, B in (("gate, 20 lanes", full, 20), ("gate, own lanes", late, own), ("gate, one lane", full, 1)):
        if not B: R[name] = None; continue
        th, q = threshold(cal, B), bound(len(cal), B); hit = x > th; R[name] = gate(hit, f, B, *factors(q), A)
        info[name] = dict(threshold=float(th), q=q, exceed=float(hit.mean()) if len(hit) else None)
        if B == 20: K, L = scan_design(q, B); R["lane scan rule"] = scan(hit, f, B, K, L)
    s = np.sort(full); n = len(s); p = (1 + n - np.searchsorted(s, x, "left")) / (n + 1)
    R["martingale, SR"] = martingale(p, f, A); R["5 consecutive (1%)"] = consecutive(x > np.quantile(full, .99), f, 5); R["conformal, 1%"] = np.flatnonzero(p <= .01).tolist()
    return R, info, m0


def device(name, fh):
    t0 = time.time(); (ts, ln, di, ad, sy), meta = read_trace(fh); npk = len(ts)
    k = np.argsort(ts, kind="stable"); disorder = float((np.diff(ts) < -1).mean()) if npk > 1 else 0.0; ts, ln, di, ad, sy = (x[k] for x in (ts, ln, di, ad, sy))
    base = np.floor(ts[0]); ts = ts - base; sec = np.unique(np.floor(ts).astype(np.int64)); gaps = np.flatnonzero(np.diff(sec) > OFF)
    a = np.r_[sec[0], sec[gaps + 1]]; b = np.r_[sec[gaps], sec[-1]] + 1; off = np.r_[0, np.cumsum(b - a)]; T = int(off[-1]); first = np.zeros(T, bool); first[off[:-1]] = True
    wall = lambda o: a[np.searchsorted(off, o, "right") - 1] + o - off[np.searchsorted(off, o, "right") - 1]
    info = dict(device=name, packets=npk, first=float(base), span_days=float((sec[-1] - sec[0]) / DAY), observed_days=T / DAY, stretches=len(a), disorder=disorder, **meta, streams={})
    rows = []; acts = []; need = FIT + PILOT + GAP + CAL + GAP
    for dn, dd in (("out", 1), ("in", 0)):
        if T < need + DAY: info["streams"][dn] = f"not entered: {T / HOUR:.1f} observed hours"; continue
        w = di == dd
        if w.sum() < 2: info["streams"][dn] = "not entered: no packets"; continue
        u, X = windows(ts[w], ln[w], ad[w], sy[w]); j = np.searchsorted(a, u, "right") - 1; pos = off[j] + u - a[j]; Y = phi(X)
        z = scores(pos, Y, T, 0); R, inf, m0 = apply_rules(z, first, T); info["streams"][dn] = inf; n = T - m0
        for r, o in R.items():
            if o is None: rows.append((name, dn, "once", r, n, "", "", "")); continue
            wk = np.bincount(np.asarray(o, int) // (7 * DAY), minlength=n // (7 * DAY) + 1) if len(o) else np.zeros(n // (7 * DAY) + 1, int)
            rows.append((name, dn, "once", r, n, len(o), blocked(o, n), " ".join(map(str, wk))))
            if r.startswith("gate") or r.startswith("lane"): acts += [(name, dn, "once", r, int(base + wall(m0 + t)), round(float(z[m0 + t]), 3)) for t in o[:2000]]
        # weekly recalibration on the preceding observed day
        tot = {}; w0 = need - GAP
        while w0 + GAP < T:
            s0 = w0 + GAP - need; e = min(T, w0 + GAP + 7 * DAY); zz = scores(pos, Y, e, s0); R, inf2, m = apply_rules(zz, first[s0:e], e - s0)
            for r, o in R.items():
                q = tot.setdefault(r, [0, 0, 0, []])
                if o is None: q[3].append("-"); continue
                q[0] += e - s0 - m; q[1] += len(o); q[2] += blocked(o, e - s0 - m); q[3].append(str(len(o)))
            w0 += 7 * DAY
        for r, q in tot.items(): rows.append((name, dn, "weekly", r, q[0], q[1], q[2], " ".join(q[3])))
    info["seconds"] = round(time.time() - t0, 1); return info, rows, acts


def main(src):
    os.makedirs(OUT, exist_ok=True)
    if os.path.isdir(src):
        files = [(os.path.join(r, f), f) for r, _, fs in os.walk(src) for f in fs if f.lower().endswith((".pcap", ".pcapng", ".cap"))]; opener = lambda p: open(p, "rb")
    else:
        Z = zipfile.ZipFile(src); files = [(i.filename, os.path.basename(i.filename)) for i in Z.infolist() if i.filename.lower().endswith((".pcap", ".pcapng", ".cap")) and not os.path.basename(i.filename).startswith("._")]; opener = lambda p: Z.open(p)
    print(len(files), "capture files"); files.sort(key=lambda x: x[1])
    for i, (p, f) in enumerate(files, 1):
        name = os.path.splitext(f)[0]; js = os.path.join(OUT, name + ".json")
        if os.path.exists(js): print(f"[{i}/{len(files)}] {name}: done before"); continue
        print(f"[{i}/{len(files)}] {name} ...", end=" ", flush=True)
        try:
            with opener(p) as fh: info, rows, acts = device(name, fh)
        except Exception as e:
            info, rows, acts = dict(device=name, error=repr(e)), [], []
        with open(js + ".tmp", "w") as g: json.dump(dict(info=info, rows=rows, actions=acts), g)
        os.replace(js + ".tmp", js)
        n = {(r[1], r[3]): r[5] for r in rows if r[2] == "once"}
        print(info.get("error") or f"{info['packets']:,} packets, {info['observed_days']:.1f} days, 20 lanes: out {n.get(('out', 'gate, 20 lanes'), '-')} in {n.get(('in', 'gate, 20 lanes'), '-')}, {info['seconds']} s")
    all_ = [json.load(open(os.path.join(OUT, f))) for f in sorted(os.listdir(OUT)) if f.endswith(".json") and not f.startswith("all")]
    json.dump(all_, open(os.path.join(OUT, "all_results.json.tmp"), "w")); os.replace(os.path.join(OUT, "all_results.json.tmp"), os.path.join(OUT, "all_results.json"))
    ids = [d["info"].get("mac_id") for d in all_ if "mac_id" in d["info"]]
    if len(set(ids)) < len(ids): print("WARNING: the same device address was picked in several files; check the addresses before using the results")
    tot = {}
    for d in all_:
        for r in d["rows"]:
            if r[5] != "": q = tot.setdefault((r[2], r[3]), [0, 0, 0]); q[0] += r[4]; q[1] += r[5]; q[2] += r[6]
    print("\ncalibrated  rule                     days  actions  per day  blocked s/day")
    for (m, r), (n, c, b) in tot.items(): print(f"{m:10}  {r:20} {n / DAY:8.1f} {c:8} {c / n * DAY:8.3f} {b / n * DAY:12.1f}")
    print("\nSend this one file back:", os.path.abspath(os.path.join(OUT, "all_results.json")))


if __name__ == "__main__":
    if len(sys.argv) != 2: sys.exit(__doc__)
    main(sys.argv[1])
