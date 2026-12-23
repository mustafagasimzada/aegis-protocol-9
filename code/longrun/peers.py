#!/usr/bin/env python3
"""What the study of remote endpoints needs of one stream. Used by second_pass.py (traces) and live_watch.py (gateway)."""
import numpy as np
DAY, K = 86400, 9


def endpoints(sec, end, m0, nd, packets=None):
    """rows (day, second, endpoint, packets) of endpoints that are new on that day or were absent in the commissioning days;
    every row that can count as unknown to a memory that holds the commissioning days, or all other days, is among them.
    sec, end: one entry per packet, or, with packets, one entry per second and endpoint"""
    pre = np.unique(end[sec < m0]); w = (sec >= m0) & (sec < m0 + nd * DAY); s, e = sec[w].astype(np.int64) - m0, end[w].astype(np.int64)
    q, inv = np.unique(s * (1 << 31) + e, return_inverse=True); c = np.bincount(inv.ravel(), None if packets is None else packets[w], len(q)).astype(np.int64); s, e = q >> 31, q & (1 << 31) - 1; day = s // DAY
    n = int(e.max()) + 1 if len(e) else 1; new = np.full(n, 10 ** 6); np.minimum.at(new, e, day); keep = (new[e] == day) | (new[e] >= K); both = np.unique(day * (1 << 31) + e); d, x = both >> 31, both & (1 << 31) - 1
    return dict(pre=pre.astype(np.int32), seen=x.astype(np.int32), seen_n=np.bincount(d, minlength=nd).astype(np.int32), day=day[keep].astype(np.int16), t=(s[keep] % DAY).astype(np.int32), end=e[keep].astype(np.int32), packets=np.minimum(c[keep], 65535).astype(np.uint16))
