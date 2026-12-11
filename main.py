"""Exact 0/1 knapsack solver, tuned for CPU time.

Reads the batch in /input/<id>.in, writes answers to
/output/<id>.out (stdin/stdout when run outside the grader).
Input: T cases; each is "N W" then N lines of "weight value".
Output: one maximum total value per case.

Every case meets one of four bounds, and the solver picks the
cheapest exact method per case:
  - every usable item fits: answer is the total value
  - n * W small: DP over capacities
  - n * total value small: DP over values
  - n <= 30: meet in the middle with Pareto pruning
A sparse Pareto-frontier DP remains as a safety net.
"""

import os
import sys
from bisect import bisect_right


def dp_capacity(items, cap):
    """DP over capacity; dp[x] = best value within weight x.
    Rows are list comprehensions over slices. (A reachable-width
    shortcut breaks this: dp is a capacity table, not an
    exact-weight one, so every row spans the full width.)"""
    dp = [0] * (cap + 1)
    for w, v in items:
        # Right-hand slice copy keeps this 0/1, not unbounded.
        dp[w:] = [a if a >= b + v else b + v
                  for a, b in zip(dp[w:], dp)]
    return dp[cap]


def dp_value(items, cap, total_v):
    """DP over value; dp[x] = least weight achieving value x."""
    inf = cap + 1
    dp = [inf] * (total_v + 1)
    dp[0] = 0
    width = 0
    for w, v in items:
        width += v
        dp[v:width + 1] = [a if a <= b + w else b + w
                           for a, b in zip(dp[v:width + 1], dp)]
    best = total_v
    while dp[best] > cap:
        best -= 1
    return best


def _states(items, cap):
    states = [(0, 0)]
    for w, v in items:
        states += [(a + w, b + v) for a, b in states if a + w <= cap]
    return states


def _pareto(pairs):
    pairs.sort()
    ws = []
    vs = []
    top = -1
    for w, v in pairs:
        if v > top:
            ws.append(w)
            vs.append(v)
            top = v
    return ws, vs


def meet_in_middle(items, cap):
    half = len(items) // 2
    rws, rvs = _pareto(_states(items[half:], cap))
    best = 0
    for w, v in _states(items[:half], cap):
        cand = v + rvs[bisect_right(rws, cap - w) - 1]
        if cand > best:
            best = cand
    return best


def frontier(items, cap):
    """Sparse DP over nondominated (weight, value) states."""
    ws = [0]
    vs = [0]
    for w, v in items:
        sw = [x + w for x in ws if x + w <= cap]
        sv = [y + v for y in vs[:len(sw)]]
        nws = []
        nvs = []
        i = j = 0
        nw, nv = len(ws), len(sw)
        top = -1
        while i < nw or j < nv:
            if j >= nv or (i < nw and ws[i] < sw[j]):
                x, y = ws[i], vs[i]
                i += 1
            elif i >= nw or sw[j] < ws[i]:
                x, y = sw[j], sv[j]
                j += 1
            else:
                x = ws[i]
                y = vs[i] if vs[i] >= sv[j] else sv[j]
                i += 1
                j += 1
            if y > top:
                nws.append(x)
                nvs.append(y)
                top = y
        ws, vs = nws, nvs
    return vs[-1]


def prune_same_weight(items, cap):
    """For a small capacity, items sharing a weight w are useful
    only in their top cap//w values; the rest can never be taken
    together with enough same-weight partners to matter."""
    by_w = {}
    for w, v in items:
        by_w.setdefault(w, []).append(v)
    kept = []
    for w, vals in by_w.items():
        room = cap // w
        if len(vals) > room:
            vals.sort(reverse=True)
            vals = vals[:room]
        kept += [(w, v) for v in vals]
    return kept


def solve_case(ws_in, vs_in, cap):
    # Fast path: everything fits (checked with C-speed sums).
    if ws_in and max(ws_in) <= cap and sum(ws_in) <= cap:
        return sum(vs_in)
    items = [(w, v) for w, v in zip(ws_in, vs_in) if v > 0 and w <= cap]
    if not items:
        return 0
    total_w = sum(w for w, v in items)
    if total_w <= cap:
        return sum(v for w, v in items)
    total_v = sum(v for w, v in items)
    n = len(items)
    eff_cap = cap if cap < total_w else total_w
    if n > 8 * eff_cap and eff_cap <= 4000:
        items = prune_same_weight(items, eff_cap)
        n = len(items)
    cap_cost = n * eff_cap
    val_cost = n * total_v
    # A meet-in-the-middle state costs roughly twenty DP cells.
    if n <= 30 and (1 << (n // 2 + 1)) * 20 < min(cap_cost, val_cost):
        return meet_in_middle(items, cap)
    if cap_cost <= val_cost and cap_cost <= 3_000_000:
        return dp_capacity(items, eff_cap)
    if val_cost <= 3_000_000:
        return dp_value(items, cap, total_v)
    if n <= 34:
        return meet_in_middle(items, cap)
    return frontier(items, cap)


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return b""
    out = []
    pos = 1
    for _ in range(nums[0]):
        n = nums[pos]
        cap = nums[pos + 1]
        pos += 2
        end = pos + 2 * n
        out.append(str(solve_case(nums[pos:end:2],
                                   nums[pos + 1:end:2], cap)))
        pos = end
    return ("\n".join(out) + "\n").encode()


def main():
    try:
        names = [f for f in os.listdir("/input") if f.endswith(".in")]
    except OSError:
        names = []
    if names:
        for name in names:
            with open("/input/" + name, "rb") as fh:
                result = solve(fh.read())
            with open("/output/" + name[:-3] + ".out", "wb") as fh:
                fh.write(result)
    else:
        sys.stdout.buffer.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
