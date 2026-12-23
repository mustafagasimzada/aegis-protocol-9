"""Botnet packets of N-BaIoT: thinned packet by packet, then merged with background seconds.

data/attack_packets.npz holds the recovered packets of the 54 sequences (at most 300 s each): time in units of 2^-16 s and
size. It replaces the thinning of per-second counts that the first evaluation used (poison_days.thin): that one scaled
the mean gap by a formula, and in about 30 % of the thinned seconds the packets would not have fitted into one second.
"""
import os
import numpy as np

UNIT = 65536


class Attacks:
    def __init__(s, path=None):
        z = np.load(path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "attack_packets.npz")); s.keys = [str(k) for k in z["keys"]]; s.H = dict(zip(s.keys, z["seconds"].tolist())); cut = np.r_[0, np.cumsum(z["packets"])]; s.P = {}
        for i, k in enumerate(s.keys): t = np.cumsum(z["dt"][cut[i]:cut[i + 1]].astype(np.int64)); s.P[k] = (t // UNIT).astype(np.int64), (t % UNIT) / UNIT, z["sizes"][z["size"][cut[i]:cut[i + 1]]]

    def seconds(s, key, keep=None):
        """per second: packets, bytes, time of the first and of the last packet inside the second"""
        k, u, b = s.P[key]; H = s.H[key]
        if keep is not None: k, u, b = k[keep], u[keep], b[keep]
        c = np.bincount(k, minlength=H).astype(float); e = np.cumsum(c).astype(int); on = c > 0; first, last = np.zeros(H), np.zeros(H); first[on] = u[e[on] - c[on].astype(int)]; last[on] = u[e[on] - 1]
        return np.c_[c, np.bincount(k, b, H), first, last]

    def thin(s, key, rate, rg): return s.seconds(key, None if rate >= 1 else rg.random(len(s.P[key][0])) < rate)


def pause(W, period, on):
    W = W.copy(); W[np.arange(len(W)) % period >= on] = 0; return W


def mix(B, W, rg):
    """features of background seconds B (log features) with attack seconds W: one more peer, no SYN credit.
    Of a background second only the mean gap is stored, so its packets occupy (n - 1) gaps, placed at random in the second."""
    n, by, pe, ga = (np.expm1(B[:, i]) for i in (0, 1, 5, 3)); n = np.round(n); on = W[:, 0] > 0; m = n + W[:, 0]; b = by + W[:, 1]; one = np.maximum(m, 1)
    span = np.clip(ga / 1e3 * np.maximum(n - 1, 0), 0, 1); lo = rg.random(len(B)) * (1 - span); hi = lo + span; has = n > 0
    lo = np.where(has, np.where(on, np.minimum(lo, W[:, 2]), lo), W[:, 2]); hi = np.where(has, np.where(on, np.maximum(hi, W[:, 3]), hi), W[:, 3])
    return np.c_[np.log1p(m), np.log1p(b), np.log1p(b / one), np.log1p(1e3 * np.where(m > 1, hi - lo, 0) / np.maximum(m - 1, 1)), np.log1p(m), np.log1p(pe + on), B[:, 6] * n / one]
