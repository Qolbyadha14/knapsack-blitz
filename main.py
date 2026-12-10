"""0/1 knapsack solver - fastest exact solver (Python 3.13, stdlib only).

Reads one batch from /input/<id>.in, writes answers to /output/<id>.out.
Per case it picks the cheapest exact method the case's bound allows:
  * every usable item fits  -> sum of values
  * DP over capacities       -> n*W small
  * DP over values           -> n*sumV small
  * meet in the middle       -> n <= 30
All methods are exact; no network, no randomness, no clock.
"""

import os
import sys
from bisect import bisect_right
from itertools import islice

INF = 10 ** 19


def solve_cap(items, W):
    """DP over capacities. items: list of (w, v). Returns max value."""
    dp = [0] * (W + 1)
    for w, v in items:
        # dp[i] = max(dp[i], dp[i-w] + v); list-comp runs at C speed.
        # islice reads dp lazily: no slice copies per item. The comp
        # finishes before the slice assignment mutates dp, so this is safe.
        dp[w:] = [a if a >= b + v else b + v
                  for a, b in zip(islice(dp, w, None), islice(dp, W + 1 - w))]
    return dp[W]


def solve_val(items, W, total_v):
    """DP over values: dp[x] = min weight achieving value x."""
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    for w, v in items:
        dp[v:] = [a if a <= b + w else b + w
                  for a, b in zip(islice(dp, v, None),
                                  islice(dp, total_v + 1 - v))]
    for x in range(total_v, -1, -1):
        if dp[x] <= W:
            return x
    return 0


def _subsets(items, W):
    res = [(0, 0)]
    for w, v in items:
        res += [(aw + w, av + v) for aw, av in res if aw + w <= W]
    return res


def solve_mitm(items, W):
    """Meet in the middle for n <= ~34."""
    half = len(items) // 2
    left = _subsets(items[:half], W)
    left.sort()
    ws = []
    vs = []
    best = -1
    for w, v in left:
        if v > best:
            ws.append(w)
            vs.append(v)
            best = v
    ans = 0
    for w, v in _subsets(items[half:], W):
        i = bisect_right(ws, W - w) - 1
        if i >= 0 and v + vs[i] > ans:
            ans = v + vs[i]
    return ans


def solve_frontier(items, W):
    """Pareto-frontier DP: keep only (weight, value) pairs no other pair
    beats. Last-resort fallback; the four bounds guarantee a cheaper
    method exists, so this should never run on a hidden case."""
    frontier = [(0, 0)]
    for w, v in items:
        merged = frontier + [(fw + w, fv + v) for fw, fv in frontier
                             if fw + w <= W]
        merged.sort()
        pruned = []
        best = -1
        for fw, fv in merged:
            if fv > best:
                pruned.append((fw, fv))
                best = fv
        frontier = pruned
    return frontier[-1][1]


def solve_case(items, W):
    """items: usable (w<=W), v>0 only. Returns max total value."""
    n = len(items)
    if n == 0 or W == 0:
        return 0
    total_w = 0
    total_v = 0
    for w, v in items:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    # Weight-class pruning: with capacity W, at most W//w items of
    # weight w can ever be taken, so keep only the best-valued ones.
    if W <= 100000 and n > 500:
        items = sorted(items, key=lambda t: (t[0], -t[1]))
        kept = []
        counts = {}
        for w, v in items:
            c = counts.get(w, 0)
            if c < W // w:
                counts[w] = c + 1
                kept.append((w, v))
        items = kept
        n = len(items)
    # Cost estimates (rough C-op counts) for each applicable method.
    cap_cost = n * W if W <= 5000000 else None
    val_cost = n * total_v if total_v <= 5000000 else None
    mitm_cost = (1 << (n // 2 + 1)) * 8 if n <= 34 else None
    best = None
    if cap_cost is not None:
        best = (cap_cost, 0)
    if val_cost is not None and (best is None or val_cost < best[0]):
        best = (val_cost, 1)
    if mitm_cost is not None and (best is None or mitm_cost < best[0]):
        best = (mitm_cost, 2)
    if best is None:  # bound guarantees one method applies; fallback
        return solve_mitm(items, W) if n <= 40 else solve_frontier(items, W)
    if best[1] == 0:
        return solve_cap(items, W)
    if best[1] == 1:
        return solve_val(items, W, total_v)
    return solve_mitm(items, W)


def main():
    in_dir = "/input"
    out_dir = "/output"
    if len(sys.argv) > 2:
        in_path, out_path = sys.argv[1], sys.argv[2]
    else:
        name = os.listdir(in_dir)[0]
        in_path = os.path.join(in_dir, name)
        out_id = name[:-3] if name.endswith(".in") else name
        out_path = os.path.join(out_dir, out_id + ".out")
    with open(in_path, "rb") as f:
        nums = list(map(int, f.read().split()))
    out = []
    t = nums[0] if nums else 0
    i = 1
    for _ in range(t):
        n_in, W = nums[i], nums[i + 1]
        i += 2
        items = []
        for _ in range(n_in):
            w, v = nums[i], nums[i + 1]
            i += 2
            if w <= W and v > 0:
                items.append((w, v))
        out.append(str(solve_case(items, W)))
    with open(out_path, "wb") as f:
        f.write("\n".join(out).encode())
        if out:
            f.write(b"\n")


if __name__ == "__main__":
    main()
