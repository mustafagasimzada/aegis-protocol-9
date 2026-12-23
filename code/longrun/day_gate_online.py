"""The day gate as a gateway runs it: one window at a time, and one update per night. Numpy only.

Decides exactly like day_gate.py (the frozen reference), but never goes back to old traffic. For every cell that only
one day contains it keeps the distance to the nearest cell of any other day; a new day can only shorten these distances.
"""
import numpy as np

RUN, GRID, START, DAY, HOLD = 5, 0.5, 9, 86400, 600
KEEP, WEIGHT = [0, 1, 2, 3, 5, 6], np.array([1, 1, 1, 1, 1, 3.0])   # log packets, bytes, size, gap (ms), peers; SYN share


def cells(F, grid=GRID): return np.round(np.atleast_2d(F)[:, KEEP] * WEIGHT / grid).astype(np.int64)
def pack(C): return sum((C[:, i] + 8) << 10 * (5 - i) for i in range(6))


def level(t, z, m=RUN, n=None):
    """largest value that m consecutive seconds all reach (with n: m of n consecutive seconds); seconds not in t have value 0"""
    i = z > 0; t, z = t[i], z[i]; n = n or m
    if len(t) < m: return 0.0
    if n == m: ok = t[m - 1:] - t[:len(t) - m + 1] == m - 1; return float(np.lib.stride_tricks.sliding_window_view(z, m)[ok].min(1).max()) if ok.any() else 0.0
    v = np.unique(z); lo, hi = -1, len(v) - 1                   # the condition is monotone in the value: bisection
    while lo < hi:
        k = (lo + hi + 1) // 2; h = t[z >= v[k]]; lo, hi = (k, hi) if len(h) >= m and (h[m - 1:] - h[:len(h) - m + 1] < n).any() else (lo, k - 1)
    return float(v[lo]) if lo >= 0 else 0.0


def events(t, z, L, m=RUN, n=None):
    """seconds at which m of the last n seconds are above L"""
    h = np.asarray(t)[np.asarray(z) > L]; n = n or m
    if len(h) < m: return np.zeros(0, np.int64)
    return h[m - 1:][h[m - 1:] - h[:len(h) - m + 1] < n]


def blocks(e, hold=HOLD):
    """start and length of the separate blocks when each event keeps the device offline for hold seconds"""
    if not len(e): return np.zeros(0, np.int64), np.zeros(0, np.int64)
    c = np.r_[0, np.flatnonzero(np.diff(e) > hold) + 1]; z = np.r_[c[1:] - 1, len(e) - 1]; return e[c], e[z] - e[c] + hold


def nearest(A, P, chunk=1 << 22):
    """squared distance from every row of A to the nearest row of P (float32, exact for these small integers)"""
    o = np.empty(len(A), np.float32); s = max(1, chunk // max(len(P), 1)); pp = (P * P).sum(1)
    for a in range(0, len(A), s): B = A[a:a + s]; o[a:a + s] = ((B * B).sum(1)[:, None] + pp - 2 * B @ P.T).min(1)
    return o


class Memory:
    def __init__(s, grid=GRID, m=RUN, span=None):
        s.grid, s.m, s.span = grid, m, span; s.n = 1; s.P = np.zeros((1024, 6), np.float32); s.cnt = np.zeros(1024, np.int32); s.own = np.full(1024, -1, np.int32); s.nn = np.zeros(1024, np.float32); s.cnt[0] = 1 << 30
        s.id = {int(pack(np.zeros((1, 6), np.int64))[0]): 0}; s.W = []; s.Y = []; s.L = 0.0; s.days = 0

    def copy(s):
        c = object.__new__(Memory); c.__dict__.update(s.__dict__); c.P, c.cnt, c.own, c.nn = s.P.copy(), s.cnt.copy(), s.own.copy(), s.nn.copy(); c.id = dict(s.id); c.W, c.Y = list(s.W), list(s.Y); return c

    def novelty(s, C): return np.sqrt(np.maximum(nearest(np.asarray(C, np.float32), s.P[:s.n]), 0)) * s.grid

    def add_day(s, C, t, w):
        """C: distinct cells of the day; t: seconds whose cell was unknown this morning, w: row of that cell in C"""
        k = s.days; s.days += 1; key = pack(C); ids = np.array([s.id.get(int(x), -1) for x in key], np.int64); new = np.flatnonzero(ids < 0); fresh = C[new].astype(np.float32); nn = s.novelty(fresh) if len(new) else np.zeros(0)
        old = ids[ids > 0]; shared = old[s.cnt[old] == 1]; changed = set(s.own[shared].tolist()); s.cnt[old] += 1; s.nn[shared] = 0
        near = np.vstack([fresh, s.P[shared]]); alone = np.flatnonzero(s.cnt[:s.n] == 1)
        if len(near) and len(alone):
            d = np.sqrt(np.maximum(nearest(s.P[alone], near), 0)) * s.grid; less = d < s.nn[alone]; s.nn[alone[less]] = d[less]; changed |= set(s.own[alone[less]].tolist())
        need = s.n + len(new)
        while need > len(s.P): s.P = np.vstack([s.P, np.zeros_like(s.P)]); s.cnt = np.r_[s.cnt, np.zeros_like(s.cnt)]; s.own = np.r_[s.own, np.full_like(s.own, -1)]; s.nn = np.r_[s.nn, np.zeros_like(s.nn)]
        ids[new] = np.arange(s.n, need); s.P[s.n:need] = fresh; s.cnt[s.n:need] = 1; s.own[s.n:need] = k; s.nn[s.n:need] = nn; s.id.update(zip(key[new].tolist(), range(s.n, need))); s.n = need
        s.W.append((np.asarray(t, np.int64), ids[w].astype(np.int32) if len(t) else np.zeros(0, np.int32))); s.Y.append(0.0); today = level(s.W[k][0], s.nn[s.W[k][1]], s.m, s.span); s.Y[k] = today
        for j in changed: a, b = s.W[j]; s.Y[j] = level(a, np.where(s.cnt[b] == 1, s.nn[b], 0), s.m, s.span)
        s.L = max(s.Y); return today

    def bytes(s): return s.n * (6 * 2 + 4 + 4 + 4) + sum(len(a) * 8 for a, _ in s.W)


class OnlineDayGate:
    """step() once a second with the seven features, end_of_day() at night.

    mode  learning  every healthy day joins the memory and the level follows (the gate of PROTOCOL-3.md)
          verified  level fixed after commissioning; only a day with an action that the owner released joins the memory
          frozen    nothing changes after commissioning
    rule  (m, n): act when m of the last n seconds are newer than the level
    limit seconds of automatic blocking per day (None: no limit). Every action blocks for HOLD seconds or extends the block. When
          the limit is used up, step() returns False for the rest of the day and `handed_over` is True: only the owner blocks then.
    """
    def __init__(s, memory=None, start=START, mode="learning", rule=(RUN, RUN), limit=None):
        s.M = memory or Memory(m=rule[0], span=rule[1]); s.start, s.mode, s.rule, s.limit = start, mode, rule, limit; s.until = 0; s.L = s.M.L; s._morning()

    def _morning(s): s.new, s.t, s.w, s.seen, s.k, s.hits, s.acted, s.used, s.handed_over, s.until = {}, [], [], set(), 0, [], False, 0, False, max(s.until - DAY, 0)

    def step(s, f):
        c = cells(f)[0]; h = 0; nu = 0.0
        for v in c: h = h << 10 | int(v) + 8
        if h in s.M.id: s.seen.add(h)
        else:
            e = s.new.get(h)
            if e is None: e = s.new[h] = (len(s.new), c, float(s.M.novelty(c[None])[0]))
            nu = e[2]; s.t.append(s.k); s.w.append(e[0])
        if s.M.days >= s.start and nu > s.L: s.hits.append(s.k)
        while s.hits and s.hits[0] <= s.k - s.rule[1]: s.hits.pop(0)
        k = s.k; s.k += 1; hit = len(s.hits) >= s.rule[0]; s.acted |= hit
        if hit:                                                      # block until k + HOLD, as far as today's limit allows
            more = k + HOLD - max(s.until, k)
            if s.limit is not None and s.used + more > s.limit: more = s.limit - s.used; s.handed_over = True
            s.until = max(s.until, k) + more; s.used += more
            if more <= 0 and s.until <= k: return False
        return hit

    def end_of_day(s, answer=None):
        """answer of the owner to an action of today: "release" (the device is healthy), "attack", or None (no answer yet).
        After commissioning a verified gate learns a day only if it acted and the answer is an explicit "release".
        A learning gate learns every day except one that was answered with "attack"."""
        if answer not in (None, "release", "attack"): raise ValueError(answer)
        commissioning = s.M.days < s.start; join = answer != "attack" if commissioning or s.mode == "learning" else s.mode == "verified" and s.acted and answer == "release"
        if join:
            known = np.array([s.M.P[s.M.id[h]] for h in s.seen], np.int64).reshape(-1, 6); C = np.vstack([np.array([e[1] for e in s.new.values()], np.int64).reshape(-1, 6), known]); s.M.add_day(C, np.array(s.t, np.int64), np.array(s.w, np.int64))
            if commissioning or s.mode == "learning": s.L = s.M.L
        s._morning(); return join


def reduce_day(memory_ids, t, F, grid=GRID):
    """what the gate needs of one finished day: its distinct cells, and the seconds with a cell unknown until then"""
    C = cells(F, grid); u, i, inv = np.unique(pack(C), return_index=True, return_inverse=True); known = np.array([int(x) in memory_ids for x in u], bool); m = ~known[inv]; return C[i], np.asarray(t)[m], inv[m]
