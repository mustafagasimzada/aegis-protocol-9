"""Day gate: quarantine only what is newer than everything that earlier days contained, compared day by day.

A day is 86,400 observed seconds. Every one-second window is rounded to a cell in log space. Its novelty is the distance
to the nearest cell that any OTHER known day contains (an idle second is always known). The level of a day is the
largest novelty that five consecutive seconds all exceed or reach. On day k+1 the gate acts when five consecutive
seconds are all newer than the largest level of days 1..k, each day being scored against the other k-1 days.
If the days are exchangeable, P(a benign day k+1 sees an action) <= 1/(k+1), whatever the dependence inside a day.
"""
import numpy as np
from scipy.spatial import cKDTree

DAY, RUN, GRID, START, BLOCK = 86400, 5, 0.5, 9, 600
KEEP, WEIGHT = [0, 1, 2, 3, 5, 6], np.array([1, 1, 1, 1, 1, 3.0])   # log packets, bytes, size, gap (ms), peers; SYN share


def cells(F, grid=GRID): return np.round(F[:, KEEP] * WEIGHT / grid).astype(np.int16)


def runs(t, z, m=RUN):
    """end times of m consecutive seconds and the smallest score in each; t sorted, seconds not in t have score 0"""
    if len(t) < m: return np.zeros(0, np.int64), np.zeros(0)
    ok = t[m - 1:] - t[:len(t) - m + 1] == m - 1; low = np.lib.stride_tricks.sliding_window_view(z, m)[ok].min(1); return t[m - 1:][ok], low


def level(t, z, m=RUN):
    i = z > 0; v = runs(t[i], z[i], m)[1]; return float(v.max()) if len(v) else 0.0


class DayGate:
    """offline replay of one stream: t = observed second of each non-idle window, F = its seven features, n = length in seconds"""

    def __init__(s, t, F, n, grid=GRID, m=RUN, start=START, order=None):
        s.grid, s.m = grid, m; s.nd = n // DAY; keep = t < s.nd * DAY; t = np.asarray(t)[keep]; C = cells(np.asarray(F, float)[keep], grid)
        s.u, inv = np.unique(np.vstack([np.zeros((1, 6), np.int16), C]), axis=0, return_inverse=True); inv = inv.ravel(); zero = inv[0]; s.P = s.u.astype(float)
        cut = np.searchsorted(t, np.arange(s.nd + 1) * DAY); order = range(s.nd) if order is None else list(order); s.nd = len(order)
        s.t = [t[cut[d]:cut[d + 1]] for d in order]; s.c = [inv[1:][cut[d]:cut[d + 1]] for d in order]; s.dc = [np.unique(c) for c in s.c]
        nu = len(s.u); cnt = np.zeros(nu, int); own = np.full(nu, -1); cnt[zero] = 10 ** 6; s.known = []; s.y = np.zeros(s.nd); s.lev = np.full(s.nd + 1, np.inf); s.acts = []
        for k in range(s.nd):
            idx = np.flatnonzero(cnt); s.known.append(idx); z = np.zeros(nu); z[s.dc[k]] = cKDTree(s.P[idx]).query(s.P[s.dc[k]])[0] * grid if len(s.dc[k]) else 0
            s.y[k] = level(s.t[k], z[s.c[k]], m)
            if k >= start and s.y[k] > s.lev[k]:
                e, v = runs(s.t[k], z[s.c[k]], m); e = e[v > s.lev[k]]; s.acts.append((k, int(e[0]), s._blocked(e), float(s.y[k]), float(s.lev[k]), s._breaks(e)))
            own[s.dc[k]] = np.where(cnt[s.dc[k]] == 0, k, -2); cnt[s.dc[k]] += 1      # the day joins the known days
            if k + 1 >= start: s.lev[k + 1] = s._leave_one_out(k + 1, cnt, own)
        s.monitored = max(s.nd - start, 0)

    @staticmethod
    def _blocked(e): return int(np.minimum(np.diff(np.r_[e, e[-1] + BLOCK]), BLOCK).sum())

    @staticmethod
    def _breaks(e): return 1 + int((np.diff(e) > BLOCK).sum())        # interruptions: blocks that do not touch

    def _leave_one_out(s, k, cnt, own):
        idx = np.flatnonzero(cnt); tr = cKDTree(s.P[idx]); L = 0.0
        for j in range(k):
            e = s.dc[j][cnt[s.dc[j]] == 1]                    # cells that only day j contains
            if not len(e): continue
            q = min(len(idx), len(e) + 1); D, I = tr.query(s.P[e], k=q); D = D.reshape(len(e), q); I = idx[I.reshape(len(e), q)]
            other = (own[I] != j) | (cnt[I] != 1); z = np.zeros(len(cnt)); z[e] = D[np.arange(len(e)), other.argmax(1)] * s.grid
            L = max(L, level(s.t[j], z[s.c[j]], s.m))
        return L

    def first(s, F, k):
        """seconds until the gate of day k acts on consecutive windows F (inf: never)"""
        z = cKDTree(s.P[s.known[k]]).query(cells(F, s.grid).astype(float))[0] * s.grid; e, v = runs(np.arange(len(z)), z, s.m); e = e[v > s.lev[k]]; return int(e[0]) + 1 if len(e) else np.inf


def add_attack(F, a):
    """add attack seconds a (packets, bytes, size, mean gap in s) to background features F: one more peer, no SYN credit"""
    n, by, pe, ga = (np.expm1(F[:, i]) for i in (0, 1, 5, 3)); m = n + a[:, 0]; b = by + a[:, 1]; on = a[:, 0] > 0
    span = np.maximum(ga / 1e3 * np.maximum(n - 1, 0), a[:, 3] * np.maximum(a[:, 0] - 1, 0)); one = np.maximum(m, 1)
    return np.c_[np.log1p(m), np.log1p(b), np.log1p(b / one), np.log1p(1e3 * span / np.maximum(m - 1, 1)), np.log1p(m), np.log1p(pe + on), F[:, 6] * n / one]
