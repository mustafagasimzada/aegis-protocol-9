#!/usr/bin/env python3
"""Reads the capture files of the CIC IoT Dataset 2022 (idle and active sessions) into one-second windows per device and direction (PROTOCOL-9.md).

    pip install numpy scipy numba pandas
    python cic_sessions.py FOLDER              FOLDER: the unpacked folders Idle and Active, in any depth
    python cic_sessions.py FOLDER --list       only shows which files belong to which session

Writes cic_out/ and at the end cic_*.zip, to be sent back. Sent back, for every hardware address that sent frames: per second the packets, bytes, mean gap,
number of remote addresses and SYN packets. Not sent back: contents and remote addresses. A session that is done is skipped when the script is started again.
Which address is which device is decided afterwards from the device list of the dataset. The gates are evaluated afterwards, by cic_eval.py.
"""
import json, os, re, struct, sys, time, zipfile
import numpy as np
from numba import njit
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_unsw as U
from recorded_attacks import repack
OUT, MOST, TWICE, HEAD = "cic_out", 96, 0.010, 96           # hardware addresses per session; seconds and bytes within which two equal frames count once


@njit(cache=True)
def _mac(b, o):
    v = np.uint64(0)
    for i in range(6): v = v << np.uint64(8) | np.uint64(b[o + i])
    return v


@njit(cache=True)
def frames(b, n, big, nano, tab, at, ts, ln, of, cp, sm, dm, st):
    """classic records in b[:n]: time, length, place and size of every frame, its two hardware addresses. A frame whose first bytes and length
    equal those of a frame at most TWICE seconds before is dropped: the lab recorded on two network cards. tab, at: hashes seen lately and when"""
    o = k = 0
    while o + 16 <= n:
        cap = U._u(b, o + 8, 4, big)
        if o + 16 + cap > n: break
        if cap >= 14:
            t = U._u(b, o, 4, big) + U._u(b, o + 4, 4, big) * (1e-9 if nano else 1e-6); size = U._u(b, o + 12, 4, big); h = np.uint64(14695981039346656037) ^ np.uint64(size)
            for i in range(min(cap, HEAD)): h = (h ^ np.uint64(b[o + 16 + i])) * np.uint64(1099511628211)
            j = int((h >> np.uint64(20)) & np.uint64(len(tab) - 1)); again = tab[j] == h and abs(t - at[j]) <= TWICE; tab[j] = h; at[j] = t; st[0] += 1
            if again: st[1] += 1
            else: ts[k] = t; ln[k] = size; of[k] = o + 16; cp[k] = cap; dm[k] = _mac(b, o + 16); sm[k] = _mac(b, o + 22); k += 1
        o += 16 + cap
    return k, o


@njit(cache=True)
def rows(b, k, ts, ln, of, cp, sm, dm, num, macs, rt, rl, rv, ri, ra, ry):
    """one row for every frame and every listed address that is its source or destination"""
    r = 0
    for i in range(k):
        for a in (sm[i], dm[i]):
            for j in range(len(num)):
                if num[j] == a:
                    d, h, s = U._frame(b, of[i], cp[i], macs[j])
                    if d == (1 if a == sm[i] else 0) or sm[i] == dm[i]: rt[r] = ts[i]; rl[r] = ln[i]; rv[r] = j; ri[r] = d; ra[r] = h; ry[r] = s; r += 1
                    break
            if sm[i] == dm[i]: break
    return r


def chunks(fh, seen):
    """(buffer in classic format, frames in it) for pcap and pcapng, block by block. seen: hashes and counters that go on from file to file"""
    head = fh.read(24); kind = {b"\xd4\xc3\xb2\xa1": (False, False), b"\xa1\xb2\xc3\xd4": (True, False), b"\x4d\x3c\xb2\xa1": (False, True), b"\xa1\xb2\x3c\x4d": (True, True)}.get(head[:4]); ng = head[:4] == b"\n\r\r\n"
    if kind is None and not ng: raise ValueError(f"neither pcap nor pcapng: {head[:4]!r}")
    big, nano = kind or (False, True); link = 1 if ng else struct.unpack((">" if big else "<") + "I", head[20:24])[0] & 0xFFFF
    if link != 1: raise ValueError(f"link type {link}, not Ethernet")
    rest = head if ng else b""; st = np.zeros(5, np.int64); face = tuple(np.zeros(65536, np.int64) for _ in range(3))
    while True:
        more = fh.read(1 << 26); buf = rest + more
        if not buf: break
        b = np.frombuffer(buf, np.uint8); size, done = len(b), 0
        if ng: out = np.empty(len(b) + 16, np.uint8); size, done = repack(b, len(b), st, *face, out); b = out[:size]
        m = len(b) // 30 + 1; a = (np.empty(m), np.empty(m, np.int64), np.empty(m, np.int64), np.empty(m, np.int64), np.empty(m, np.uint64), np.empty(m, np.uint64)); k, used = frames(b, len(b), big, nano, seen[0], seen[1], *a, seen[2]); yield b, k, a
        rest = buf[done if ng else used:]
        if not more or st[4]: break
    if st[4]: raise ValueError("damaged pcapng file")
    seen[3][0] += len(rest); seen[3][1] += st[2] + st[3]


def session(paths):
    """windows of one session from its files, and what was seen"""
    new = lambda: (np.zeros(1 << 16, np.uint64), np.full(1 << 16, -1e18), np.zeros(2, np.int64), np.zeros(2, np.int64)); seen = new(); count = {}
    for p in paths:                                                          # first pass: who sends
        with open(p, "rb") as fh:
            for _, k, a in chunks(fh, seen):
                u, c = np.unique(a[4][:k], return_counts=True)
                for x, y in zip(u.tolist(), c.tolist()): count[x] = count.get(x, 0) + y
    who = sorted((x for x in count if x and not x >> 40 & 1), key=lambda x: (-count[x], x))[:MOST]; num = np.array(who, np.uint64); macs = np.array([list(x.to_bytes(6, "big")) for x in who], np.uint8).reshape(-1, 6); seen = new(); parts = []; lo, hi = np.inf, -np.inf
    for p in paths:
        with open(p, "rb") as fh:
            for b, k, a in chunks(fh, seen):
                r = (np.empty(2 * k), np.empty(2 * k, np.int64), np.empty(2 * k, np.int16), np.empty(2 * k, np.int8), np.empty(2 * k, np.int64), np.empty(2 * k, np.int8)); n = rows(b, k, *a, num, macs, *r); parts.append([x[:n].copy() for x in r])
                if k: lo, hi = min(lo, a[0][:k].min()), max(hi, a[0][:k].max())
    if not parts or not np.isfinite(lo): raise ValueError("no frames")
    ts, ln, dv, di, ad, sy = (np.concatenate(x) for x in zip(*parts)); del parts; o = np.lexsort((ts, di, dv)); ts, ln, dv, di, ad, sy = (x[o] for x in (ts, ln, dv, di, ad, sy)); arr = {}
    for j, x in enumerate(who):
        for d, v in (("out", 1), ("in", 0)):
            a, e = np.searchsorted(dv.astype(np.int32) * 2 + di, [2 * j + v, 2 * j + v + 1])
            if e > a: u, X = U.windows(ts[a:e], ln[a:e], ad[a:e], sy[a:e]); n = x.to_bytes(6, "big").hex(); arr |= {f"{n}|{d}|t": u.astype(np.uint32), f"{n}|{d}|X": np.c_[X[:, 0], X[:, 1], X[:, 5], np.round(X[:, 6] * X[:, 0])].astype(np.uint32), f"{n}|{d}|gap": X[:, 3].astype(np.float32)}
    info = dict(files=[dict(name=os.path.basename(p), bytes=os.path.getsize(p)) for p in paths], first=float(lo), last=float(hi), frames=int(seen[2][0]), frames_twice=int(seen[2][1]), bytes_unread=int(seen[3][0]), frames_left_out=int(seen[3][1]), senders=[dict(mac=x.to_bytes(6, "big").hex(), frames=count[x]) for x in sorted(count, key=lambda x: -count[x])[:300]]); return arr, info


def find(folder):
    """{"I211102": files}: idle or active from the nearest folder or the file name, the date from the file name or else from the folder"""
    S, odd = {}, []
    for r, _, fs in os.walk(folder):
        for f in fs:
            if not f.lower().endswith((".pcap", ".pcapng", ".cap")): continue
            rel = os.path.relpath(os.path.join(r, f), folder); parts = [os.path.basename(os.path.abspath(folder)).lower()] + rel.replace("\\", "/").lower().split("/"); kind = next((k for q in reversed(parts) for k, w in (("I", "idle"), ("A", "active")) if w in q), None); date = None
            for q in reversed(parts):
                for m in re.finditer(r"(?<!\d)(?:20)?(2[12])[-_. ]?(\d\d)[-_. ]?(\d\d)(?!\d)", q):
                    if 1 <= int(m[2]) <= 12 and 1 <= int(m[3]) <= 31: date = m[1] + m[2] + m[3]; break
                if date: break
            if kind and date and not any(w in q for q in parts[1:-1] for w in ("attack", "power", "interaction", "scenario")): S.setdefault(kind + date, []).append(os.path.join(r, f))
            else: odd.append(rel)
    return {k: sorted(S[k]) for k in sorted(S)}, odd


def main(folder, only_list=False):
    S, odd = find(folder); print(sum(k[0] == "I" for k in S), "idle and", sum(k[0] == "A" for k in S), "active sessions found")
    for k, p in S.items(): print("  ", k, *(f"{os.path.relpath(x, folder)} ({os.path.getsize(x) / 1e6:.0f} MB)" for x in p))
    if odd: print(len(odd), "capture files without a date or a kind are left out, for example", *odd[:5])
    if only_list: return
    if not S: sys.exit("nothing to read. Send this output.")
    os.makedirs(OUT, exist_ok=True); failed = []
    for i, (k, p) in enumerate(S.items(), 1):
        dst = os.path.join(OUT, k + ".npz")
        if os.path.exists(dst): print(f"[{i}/{len(S)}] {k}: done before"); continue
        t0 = time.time()
        try: arr, info = session(p)
        except (ValueError, OSError) as x: failed.append(f"{k}: {x}"); print(f"[{i}/{len(S)}] NOT READ, {failed[-1]}", flush=True); continue
        np.savez_compressed(dst + ".tmp.npz", info=json.dumps(info), **arr); os.replace(dst + ".tmp.npz", dst); print(f"[{i}/{len(S)}] {k}: {info['frames']:,} frames, {info['frames_twice']:,} of them seen twice, {(info['last'] - info['first']) / 3600:.1f} hours, {len(info['senders'])} senders, {info['bytes_unread']} bytes unread ({time.time() - t0:.0f} s)", flush=True)
    if failed: print("\nThese sessions could not be read. Send this list:"); [print("  ", x) for x in failed]
    n, size, z, zips = 0, 1e18, None, []
    for f in sorted(x for x in os.listdir(OUT) if re.fullmatch(r"[AI]\d{6}\.npz", x)):
        p = os.path.join(OUT, f); b = os.path.getsize(p)
        if size + b > 24e6: z and z.close(); n += 1; size = 0; zips.append(os.path.abspath(f"cic_{n}.zip")); z = zipfile.ZipFile(zips[-1], "w", zipfile.ZIP_STORED)
        z.write(p, f); size += b
    if z: z.close()
    print("\nSend back, together with the device list of the dataset:"); [print("  ", x, f"{os.path.getsize(x) / 1e6:.1f} MB") for x in zips]


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] != "--list"): sys.exit(__doc__)
    main(sys.argv[1], len(sys.argv) == 3)
