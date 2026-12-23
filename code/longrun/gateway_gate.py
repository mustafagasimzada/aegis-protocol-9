"""The day gate as the gateway should run it: day_gate_online.py with its enforcement corrected.

day_gate_online.py is kept as it was when protocols 5 to 8 were fixed. Its decisions are those of the article, but its class OnlineDayGate
handles blocks in a way that breaks Corollary 3, and nothing in the frozen tests used that part:
  - a block that began at the end of a day went on into the next day without being charged there, so a day could be blocked for longer than the limit;
  - with the rule "10 of 30" it renewed a block in seconds that were not above the level, as long as ten earlier ones were still in the span.
Here a block ends at the latest with its day, every blocked second is charged to the day in which it lies, and only a second above the level
can act. So the time blocked on a day is at most the limit, and zero on a day without an action. The owner may also answer late.
"""
import numpy as np
import day_gate_online as O
DAY, HOLD = O.DAY, O.HOLD


def cut_blocks(e, limit=None, hold=HOLD, day=DAY):
    """start and length of the separate blocks of one day; e: seconds of the day with an action. Blocks end with the day and share the limit"""
    b, l = O.blocks(np.asarray(e, np.int64), hold); l = np.minimum(b + l, day) - b
    if limit is not None and len(l): c = np.minimum(np.cumsum(l), limit); l = np.diff(np.r_[0, c]); b, l = b[l > 0], l[l > 0]
    return b, l


class GatewayGate(O.OnlineDayGate):
    """step() once a second with the seven features, end_of_day() after 86,400 seconds; see OnlineDayGate for mode, rule and limit.

    step() is true if this second acts, that is starts or extends a block. `blocked` says whether a block is in force.
    A day with an action whose alarm nobody has answered waits in `pending`; release(day) or confirm_attack(day) may come later.

    wait: staged action. The first action only caps the device (`capped`); it is quarantined (`blocked`) if the gate acts again at least `wait` seconds
    after the cap began and while it is in force. The daily limit then counts the quarantine alone. None: quarantine at once."""
    def __init__(s, *a, wait=None, **k): s.day, s.pending, s.wait = 0, {}, wait; super().__init__(*a, **k); s.day = s.M.days
    def _morning(s): super()._morning(); s.until = 0; s.began = s.soft = 0

    @property
    def capped(s): return (s.until if s.wait is None else s.soft) > s.k - 1 and s.acted

    @property
    def blocked(s): return s.until > s.k - 1 and s.used > 0

    def step(s, f): return s.second(O.cells(f)[0])

    def second(s, c):
        h = 0; nu = 0.0
        for v in c: h = h << 10 | int(v) + 8
        if h in s.M.id: s.seen.add(h)
        else:
            e = s.new.get(h)
            if e is None: e = s.new[h] = (len(s.new), c, float(s.M.novelty(c[None])[0]))
            nu = e[2]; s.t.append(s.k); s.w.append(e[0])
        k = s.k; s.k += 1
        if not (s.M.days >= s.start and nu > s.L): return False
        s.hits.append(k)
        while s.hits[0] <= k - s.rule[1]: s.hits.pop(0)
        if len(s.hits) < s.rule[0]: return False
        if s.wait is not None:
            if not s.acted or k > s.soft: s.began = k
            s.soft = min(k + HOLD, DAY)
            if k - s.began < s.wait: s.acted = True; return True
        s.acted = True; more = min(k + HOLD, DAY) - max(s.until, k)
        if s.limit is not None and s.used + more > s.limit: more = s.limit - s.used; s.handed_over = True
        s.until = max(s.until, k) + more; s.used += more; return more > 0 or s.until > k

    def _cells(s): known = np.array([s.M.P[s.M.id[h]] for h in s.seen], np.int64).reshape(-1, 6); return np.vstack([np.array([e[1] for e in s.new.values()], np.int64).reshape(-1, 6), known]), np.array(s.t, np.int64), np.array(s.w, np.int64)

    def end_of_day(s, answer=None):
        wait = s.mode == "verified" and s.acted and answer is None and s.M.days >= s.start; day = s._cells() if wait else None; r = super().end_of_day(answer)
        if wait: s.pending[s.day] = day
        s.day += 1; return r

    def release(s, day):
        """late answer: the device was healthy on that day. Its cells join the memory; the level stays"""
        C, t, w = s.pending.pop(day); s.M.add_day(C, t, w)
    def confirm_attack(s, day): s.pending.pop(day)
