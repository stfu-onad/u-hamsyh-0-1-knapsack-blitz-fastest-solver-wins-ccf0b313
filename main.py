import os
from bisect import bisect_right


def cap_swar(items, W, tot_v, max_v):
    # DP over capacities, packed into one big int: B bits per capacity.
    # dp[c] = best value with weight <= c.  Fields stay below 2**(B-1),
    # so the guard bit gives a branchless SWAR elementwise max.
    B = (tot_v + max_v).bit_length() + 1
    fields = W + 1
    rep = 1
    k = 1
    while k < fields:
        rep |= rep << (B * k)
        k *= 2
    full = (1 << (B * fields)) - 1
    rep &= full
    H = rep << (B - 1)
    Bm1 = B - 1
    dp = 0
    for w, v in items:
        cand = ((dp + v * rep) << (w * B)) & full
        mbit = ((dp | H) - cand) & H
        mask = (mbit << 1) - (mbit >> Bm1)
        dp = cand ^ ((dp ^ cand) & mask)
    return (dp >> (W * B)) & ((1 << B) - 1)


def cap_plain(items, W):
    dp = [0] * (W + 1)
    for w, v in items:
        dp[w:] = [a if a >= b + v else b + v for a, b in zip(dp[w:], dp)]
    return dp[W]


def val_swar(items, W, tot_v, max_w):
    # DP over values, packed SWAR.  Field v holds K - (min weight for
    # exact value v), or 0 when unreachable; K = W + max_w + 1, so a
    # field is feasible (weight <= W) iff it exceeds max_w.
    K = W + max_w + 1
    B = (K.bit_length() + 8) // 8 * 8
    fields = tot_v + 1
    step = B // 8
    rep = int.from_bytes((1).to_bytes(step, "little") * fields, "little")
    full = (1 << (B * fields)) - 1
    H = rep << (B - 1)
    low = rep * ((1 << (B - 1)) - 1)
    Bm1 = B - 1
    dp = K
    for w, v in items:
        diff = (dp | H) - w * rep
        mbit = diff & H
        mask = (mbit << 1) - (mbit >> Bm1)
        cand = (((diff & low) & mask) << (v * B)) & full
        mbit = ((dp | H) - cand) & H
        mask = (mbit << 1) - (mbit >> Bm1)
        dp = cand ^ ((dp ^ cand) & mask)
    bs = dp.to_bytes(fields * step, "little")
    for i in range(tot_v, -1, -1):
        if int.from_bytes(bs[i * step:(i + 1) * step], "little") > max_w:
            return i
    return 0


def mitm(items, W, tot_v):
    # Meet in the middle; subsets packed as (weight << S) | value.
    S = tot_v.bit_length() or 1
    vmask = (1 << S) - 1
    h = len(items) // 2

    def enum(part):
        lst = [0]
        for w, v in part:
            d = (w << S) | v
            lst += [x + d for x in lst]
        lst.sort()
        ws = []
        vs = []
        best = -1
        for x in lst:
            w = x >> S
            if w > W:
                break
            v = x & vmask
            if v > best:
                best = v
                ws.append(w)
                vs.append(v)
        return ws, vs

    w1, v1 = enum(items[:h])
    w2, v2 = enum(items[h:])
    br = bisect_right
    return max(v + v2[br(w2, W - w) - 1] for w, v in zip(w1, v1))


def bnb(items, W, node_cap, max_v):
    # Exact branch and bound, density order, fractional bound in
    # integers.  Returns -1 when the node cap is exceeded.
    it = sorted(items, key=lambda x: x[1] / x[0], reverse=True)
    n = len(it)
    for i in range(1, n):  # exact density order (float sort is near)
        while i > 0 and it[i][1] * it[i - 1][0] > it[i - 1][1] * it[i][0]:
            it[i], it[i - 1] = it[i - 1], it[i]
            i -= 1
    ws = [w for w, v in it]
    vs = [v for w, v in it]
    pw = [0]
    pv = [0]
    for w, v in it:
        pw.append(pw[-1] + w)
        pv.append(pv[-1] + v)
    best = max_v
    cap = W
    greedy = 0
    for w, v in it:
        if w <= cap:
            cap -= w
            greedy += v
    if greedy > best:
        best = greedy
    stack = [(0, W, 0)]
    nodes = 0
    br = bisect_right
    while stack:
        i, cap, val = stack.pop()
        nodes += 1
        if nodes > node_cap:
            return -1
        if val > best:
            best = val
        if i >= n:
            continue
        if pw[n] - pw[i] <= cap:
            cand = val + pv[n] - pv[i]
            if cand > best:
                best = cand
            continue
        j = br(pw, pw[i] + cap, i, n + 1) - 1
        bound = val + pv[j] - pv[i]
        if j < n:
            bound += (cap - (pw[j] - pw[i])) * vs[j] // ws[j]
        if bound <= best:
            continue
        w = ws[i]
        v = vs[i]
        stack.append((i + 1, cap, val))
        if w <= cap:
            stack.append((i + 1, cap - w, val + v))
    return best


def solve(items, W):
    n = len(items)
    if W <= 4096 and n > 200 and n > 2 * W:
        # Keep only the best W//w items of each weight w: more than
        # that of one weight can never fit together.
        buckets = [[] for _ in range(W + 1)]
        for w, v in items:
            buckets[w].append(v)
        items = []
        for w in range(1, W + 1):
            b = buckets[w]
            if b:
                b.sort(reverse=True)
                items.extend((w, v) for v in b[:W // w])
        n = len(items)
    ws, vs = zip(*items)
    tot_w = sum(ws)
    tot_v = sum(vs)
    if tot_w <= W or n == 1:
        return tot_v
    max_v = max(vs)
    max_w = max(ws)
    # Cost model in plain-DP-cell equivalents, calibrated locally:
    # a SWAR item costs ~0.07 cells per packed byte plus overhead.
    Bcap = (tot_v + max_v).bit_length() + 1
    cost_swar = n * ((W + 1) * Bcap * 0.009 + 10)
    cost_plain = n * (W + 1) if W <= 200000 else 1e30
    K = W + max_w + 1
    Bval = (K.bit_length() + 8) // 8 * 8
    cost_val = n * ((tot_v + 1) * Bval * 0.011 + 14) if tot_v <= 200000 else 1e30
    cost_mitm = (1 << ((n + 1) // 2)) * 36 if n <= 34 else 1e30
    best_cost = min(cost_swar, cost_plain, cost_val, cost_mitm)
    if n <= 34:
        budget = int(min(6000, best_cost // 40))
        if budget >= 200:
            ans = bnb(items, W, budget, max_v)
            if ans >= 0:
                return ans
    if best_cost == cost_mitm:
        return mitm(items, W, tot_v)
    if best_cost == cost_val:
        return val_swar(items, W, tot_v, max_w)
    if best_cost == cost_plain:
        return cap_plain(items, W)
    return cap_swar(items, W, tot_v, max_v)


def main():
    name = os.listdir("/input")[0]
    with open("/input/" + name, "rb") as f:
        nums = list(map(int, f.read().split()))
    out = []
    idx = 1
    for _ in range(nums[0]):
        N = nums[idx]
        W = nums[idx + 1]
        idx += 2
        end = idx + 2 * N
        ws = nums[idx:end:2]
        vs = nums[idx + 1:end:2]
        idx = end
        if sum(ws) <= W:
            out.append(sum(vs))
            continue
        items = [(w, v) for w, v in zip(ws, vs) if w <= W and v]
        out.append(solve(items, W) if items else 0)
    os.makedirs("/output", exist_ok=True)
    stem = name[:-3] if name.endswith(".in") else name
    with open("/output/" + stem + ".out", "w") as f:
        f.write("\n".join(map(str, out)) + "\n")


main()
