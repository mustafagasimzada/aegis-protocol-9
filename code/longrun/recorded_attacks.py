#!/usr/bin/env python3
"""Reads the UNSW attack traces (get_unsw_attacks.py) into one-second windows per device and direction.

    pip install numpy scipy numba pandas scikit-learn
    python recorded_attacks.py FOLDER

FOLDER holds the daily files YY-MM-DD.pcap, annotations.zip and attackinfo.xlsx. Writes recorded_out/ and at the end recorded_*.zip, to
be sent back. Sent back: per second the packets, bytes, mean gap, number of remote addresses and SYN packets, and which remote endpoints are
unusual, as numbers. Not sent back: contents and addresses. A daily file that is done is skipped when the script is started again. The
gates are evaluated afterwards, by a protocol that is fixed before these files are opened (PROTOCOL-7.md).
"""
import os, re, struct, sys, time, zipfile
import numpy as np
from numba import njit
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_unsw as U
from second_pass import _peer, levels
OUT = "recorded_out"
# the ten devices that were attacked (annotations.zip has one file per hardware address, attackinfo.xlsx names the devices)
MACS = dict(BelkinWemoMotionSensor="ec1a59832811", BelkinWemoSwitch="ec1a5979f489", SamsungCamera="00166cab6b88", TPLinkSmartPlug="50c7bf005639", NetatmoWelcome="70ee50183443", AmazonEcho="44650d56ccd3", PhilipsHue="0017882b9a25", iHome="74c63b29d71d", LiFXBulb="d073d5018308", Chromecast="f4f5d88f0a3c")
SPAN = lambda m, a, b: [f"18-{m:02d}-{d:02d}" for d in range(a, b + 1)]
# block: nine quiet days for commissioning, days to watch
BLOCKS = dict(june=(SPAN(6, 9, 17), SPAN(5, 28, 31) + SPAN(6, 1, 8) + SPAN(6, 18, 20)), october=(SPAN(10, 10, 18), SPAN(10, 19, 29)))


@njit(cache=True)
def parse(b, n, big, nano, macs, ts, ln, dv, di, ad, sy, src, ep, sv, ky):
    """every frame from or to one of macs; a frame between two of them gives two rows. src: number of frames by the last two bytes of the sender"""
    o = k = 0
    while o + 16 <= n:
        cap = U._u(b, o + 8, 4, big)
        if o + 16 + cap > n: break
        if cap >= 14:
            src[int(b[o + 26]) << 8 | b[o + 27]] += 1
            for j in range(len(macs)):
                if (b[o + 21] == macs[j, 5] and b[o + 20] == macs[j, 4]) or (b[o + 27] == macs[j, 5] and b[o + 26] == macs[j, 4]):
                    d, h, s = U._frame(b, o + 16, cap, macs[j])
                    if d >= 0:
                        ts[k] = U._u(b, o, 4, big) + U._u(b, o + 4, 4, big) * (1e-9 if nano else 1e-6); ln[k] = U._u(b, o + 12, 4, big); dv[k] = j; di[k] = d; ad[k] = h; sy[k] = s; ep[k], sv[k] = _peer(b, o + 16, cap, macs[j])
                        x = ep[k] * np.uint64(0x9E3779B97F4A7C15); x ^= x >> np.uint64(32); x = (x ^ np.uint64(sv[k])) * np.uint64(0xD6E8FEB86659FD93); ky[k] = x ^ (x >> np.uint64(32)); k += 1
        o += 16 + cap
    return k, o


@njit(cache=True)
def repack(b, n, st, link, tick, off, out):
    """packet blocks of pcapng as records of the classic format (little-endian, nanoseconds), for parse. st: byte order, interfaces so far,
    frames of other link types, blocks without a time, 1 if the file is damaged"""
    o = w = 0
    while o + 12 <= n:
        if b[o] == 0x0A and b[o + 1] == 0x0D and b[o + 2] == 0x0D and b[o + 3] == 0x0A: st[0] = b[o + 8] == 0x1A; st[1] = 0                 # a new section
        big = st[0] == 1; kind, size = U._u(b, o, 4, big), U._u(b, o + 4, 4, big)
        if size < 12 or size % 4: st[4] = 1; break
        if o + size > n: break
        if kind == 1:                                                       # interface: link type, resolution (option 9) and offset (option 14) of its clock
            i = st[1]; link[i] = U._u(b, o + 8, 2, big); tick[i] = 1000000; off[i] = 0; q = o + 16
            while q + 4 <= o + size - 4:
                c, l = U._u(b, q, 2, big), U._u(b, q + 2, 2, big)
                if c == 0: break
                if c == 9 and l == 1:
                    v = int(b[q + 4]); tick[i] = 1
                    for _ in range(v & 127): tick[i] *= 2 if v & 128 else 10
                if c == 14 and l == 8: off[i] = U._u(b, q + 4 + (0 if big else 4), 4, big) << 32 | U._u(b, q + 4 + (4 if big else 0), 4, big)
                q += 4 + (l + 3) // 4 * 4
            st[1] += 1
        elif kind == 6 or kind == 2:
            i = U._u(b, o + 8, 4 if kind == 6 else 2, big); cap = U._u(b, o + 20, 4, big)
            if i >= st[1] or 32 + cap > size: st[4] = 1; break
            if link[i] != 1: st[2] += 1
            else:
                t = U._u(b, o + 12, 4, big) << 32 | U._u(b, o + 16, 4, big); a = t // tick[i] + off[i]; f = int((t % tick[i]) * (1e9 / tick[i]) + .5)
                for x in (a, f, cap, U._u(b, o + 24, 4, big)):
                    for j in range(4): out[w] = (x >> (8 * j)) & 255; w += 1
                out[w:w + cap] = b[o + 28:o + 28 + cap]; w += cap
        elif kind == 3: st[3] += 1
        o += size
    return w, o


def read(fh, macs):
    head = fh.read(24); kind = {b"\xd4\xc3\xb2\xa1": (False, False), b"\xa1\xb2\xc3\xd4": (True, False), b"\x4d\x3c\xb2\xa1": (False, True), b"\xa1\xb2\x3c\x4d": (True, True)}.get(head[:4])
    ng = head[:4] == b"\n\r\r\n"
    if kind is None and not ng: raise ValueError(f"neither pcap nor pcapng: {head[:4]!r}")
    big, nano = kind or (False, True); link = 1 if ng else struct.unpack((">" if big else "<") + "I", head[20:24])[0] & 0xFFFF
    if link != 1: raise ValueError(f"link type {link}, not Ethernet")
    src = np.zeros(65536, np.int64); parts = []; rest = head if ng else b""; num, ends = {}, []; st = np.zeros(5, np.int64); face = (np.zeros(65536, np.int64), np.zeros(65536, np.int64), np.zeros(65536, np.int64))
    while True:
        more = fh.read(1 << 26); buf = rest + more
        if not buf: break
        b = np.frombuffer(buf, np.uint8); size, done = len(b), 0
        if ng: out = np.empty(len(b), np.uint8); size, done = repack(b, len(b), st, *face, out); b = out[:size]
        k = 2 * (len(b) // 30 + 1); a = (np.empty(k), np.empty(k, np.int32), np.empty(k, np.int8), np.empty(k, np.int8), np.empty(k, np.int64), np.empty(k, np.int8)); e = (np.empty(k, np.uint64), np.empty(k, np.uint32), np.empty(k, np.uint64)); got, used = parse(b, len(b), big, nano, macs, *a, src, *e)
        u, i, inv = np.unique(e[2][:got], return_index=True, return_inverse=True); ids = np.empty(len(u), np.int32)
        for j, (key, q) in enumerate(zip(u.tolist(), i.tolist())):
            if key not in num: num[key] = len(ends); ends.append((int(e[0][q]), int(e[1][q])))
            ids[j] = num[key]
        parts.append([x[:got].copy() for x in a] + [ids[inv.ravel()]]); rest = buf[done if ng else used:]
        if not more or st[4]: break
    if st[4]: raise ValueError("damaged pcapng file")
    if st[2] or st[3]: print(f"   {st[2]:,} frames of other link types and {st[3]:,} frames without a time were left out")
    return [np.concatenate(x) for x in zip(*parts)] if parts else [np.zeros(0)] * 7, src, len(rest), ends


def unusual(block):
    """endpoints of one block, for every stream: which were seen on each day, and the seconds of those seen on fewer than two commissioning days.
    An endpoint of two or more of these days is known to every memory that the protocol uses, whatever day is left out."""
    fit, watch = BLOCKS[block]; days = [d for d in fit + watch if os.path.exists(os.path.join(OUT, d + ".ends.npz"))]; Z = [np.load(os.path.join(OUT, d + ".ends.npz")) for d in days]; E = [(z["ep"], z["sv"]) for z in Z]
    if not days: return None
    ep, sv = (np.concatenate([e[i] for e in E]) for i in (0, 1)); u, inv = np.unique(np.rec.fromarrays([ep, sv], names="a,b"), return_inverse=True); inv = inv.ravel(); cut = np.r_[0, np.cumsum([len(e[0]) for e in E])]; no = [inv[a:b] for a, b in zip(cut, cut[1:])]; out = {"ends_" + k: v for k, v in levels(u["a"].astype(np.uint64), u["b"].astype(np.uint32)).items()}; out["days"] = np.array(days)
    for s in sorted({k[:-2] for z in Z for k in z.files if k.endswith("|t")}):
        P = [(z[s + "|t"], no[i][z[s + "|e"]], z[s + "|n"]) if s + "|t" in z.files else (np.zeros(0, np.uint32), np.zeros(0, int), np.zeros(0, np.uint16)) for i, z in enumerate(Z)]; seen = [np.unique(p[1]) for p in P]; c = np.zeros(len(u), int); [np.add.at(c, x, 1) for d, x in zip(days, seen) if d in fit]; rows = [(np.full(m.sum(), i, np.int16), p[0][m], p[1][m].astype(np.int32), p[2][m]) for i, p in enumerate(P) for m in [c[p[1]] < 2]]
        out |= {f"{s}|seen": np.concatenate(seen).astype(np.int32), f"{s}|seen_n": np.array([len(x) for x in seen], np.int32)} | {f"{s}|{k}": np.concatenate(x) for k, x in zip(("day", "t", "end", "packets"), zip(*rows))}
    return out


def main(folder):
    os.makedirs(OUT, exist_ok=True); names = list(MACS); macs = np.array([list(bytes.fromhex(m)) for m in MACS.values()], np.uint8); files = sorted(f for f in os.listdir(folder) if re.fullmatch(r"\d\d-\d\d-\d\d\.pcap", f)); print(len(files), "daily files")
    if not files: sys.exit("no files YY-MM-DD.pcap in " + folder)
    lack = [d for b in BLOCKS.values() for d in b[0] + b[1] if d + ".pcap" not in files]
    if lack: print("still missing:", " ".join(lack), "\n(run get_unsw_attacks.py with --all, then this script again; what is done stays done)")
    failed = []
    for i, f in enumerate(files, 1):
        dst = os.path.join(OUT, f[:-5] + ".npz")
        if os.path.exists(dst): print(f"[{i}/{len(files)}] {f}: done before"); continue
        t0 = time.time()
        try:
            with open(os.path.join(folder, f), "rb") as fh: (ts, ln, dv, di, ad, sy, en), src, left, ends = read(fh, macs)
        except (ValueError, OSError) as x: failed.append(f"{f}: {x}"); print(f"[{i}/{len(files)}] NOT READ, {failed[-1]}", flush=True); continue
        o = np.argsort(ts, kind="stable"); ts, ln, dv, di, ad, sy, en = (x[o] for x in (ts, ln, dv, di, ad, sy, en)); arr = dict(left=left, frames=src.sum()); loc = dict(ep=np.array([e[0] for e in ends], np.uint64), sv=np.array([e[1] for e in ends], np.uint32))
        for j, n in enumerate(names):
            for d, v in (("out", 1), ("in", 0)):
                w = (dv == j) & (di == v)
                if w.any():
                    u, X = U.windows(ts[w], ln[w], ad[w], sy[w]); arr |= {f"{n}|{d}|t": u.astype(np.uint32), f"{n}|{d}|X": np.c_[X[:, 0], X[:, 1], X[:, 5], np.round(X[:, 6] * X[:, 0])].astype(np.uint32), f"{n}|{d}|gap": X[:, 3].astype(np.float32)}
                    q, c = np.unique(np.floor(ts[w]).astype(np.int64) << 24 | en[w], return_counts=True); loc |= {f"{n}|{d}|t": (q >> 24).astype(np.uint32), f"{n}|{d}|e": (q & 0xFFFFFF).astype(np.int32), f"{n}|{d}|n": np.minimum(c, 65535).astype(np.uint16)}
        known = {int(m[-4:], 16) for m in MACS.values()}; top = [(int(src[x]), f"{x:04x}") for x in np.argsort(-src)[:14] if src[x] and x not in known]; arr["others"] = np.array([f"{a}:{b}" for a, b in top]); np.savez_compressed(os.path.join(OUT, f[:-5] + ".ends.npz"), **loc); np.savez_compressed(dst + ".tmp.npz", **arr); os.replace(dst + ".tmp.npz", dst)
        print(f"[{i}/{len(files)}] {f}: {src.sum():,} frames, {len(ts):,} of the listed devices, {left} bytes unread ({time.time() - t0:.0f} s)", flush=True)
    if failed: print("\nThese files could not be read. Send this list:"); [print("  ", x) for x in failed]
    made = [os.path.join(folder, x) for x in ("annotations.zip", "attackinfo.xlsx") if os.path.exists(os.path.join(folder, x))]
    for b in BLOCKS:
        if (e := unusual(b)) is not None: p = os.path.join(OUT, f"endpoints_{b}.npz"); np.savez_compressed(p, **e); made.append(p)
    made += [os.path.join(OUT, x) for x in sorted(os.listdir(OUT)) if re.fullmatch(r"\d\d-\d\d-\d\d\.npz", x)]; n = 0; size = 1e18; z = None; zips = []
    for p in made:
        b = os.path.getsize(p)
        if size + b > 24e6: z and z.close(); n += 1; size = 0; zips.append(os.path.abspath(f"recorded_{n}.zip")); z = zipfile.ZipFile(zips[-1], "w", zipfile.ZIP_DEFLATED)
        z.write(p, os.path.basename(p)); size += b
    z.close(); print("\nSend back:"); [print("  ", x, f"{os.path.getsize(x) / 1e6:.1f} MB") for x in zips]


if __name__ == "__main__":
    if len(sys.argv) != 2: sys.exit(__doc__)
    main(sys.argv[1])
