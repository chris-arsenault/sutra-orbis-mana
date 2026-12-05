"""Cross-text alignment over unit-vector sequences.

Anchors are high-similarity unit pairs. Ordered chains of anchors propose regions; a local
alignment inside each region (Smith–Waterman with affine gaps, Gotoh's formulation) traces the
ordered correspondence with insertions and deletions. Constrained warping and entropic optimal
transport are global and order-free controls for bounded spans.
"""

import bisect

import numpy as np


def neighborhood_means(a, b, k, chunk=2048):
    """Mean of each row's k highest similarities to the other side, in both directions."""
    k = max(1, min(k, len(a), len(b)))
    ra = np.empty(len(a))
    for s in range(0, len(a), chunk):
        block = a[s:s + chunk] @ b.T
        ra[s:s + chunk] = -np.sort(-np.partition(block, -k, axis=1)[:, -k:], axis=1).mean(axis=1)
    rb = np.empty(len(b))
    for s in range(0, len(b), chunk):
        block = b[s:s + chunk] @ a.T
        rb[s:s + chunk] = np.partition(block, -k, axis=1)[:, -k:].mean(axis=1)
    return ra, rb


def anchors(a, b, k, method="csls", csls_k=10, chunk=2048):
    """Top-k targets in b for every unit of a. With method "csls" scores are cross-domain
    similarity local scaling, 2cos - r_a - r_b (Conneau et al. 2018), which demotes hubs; raw
    cosine is kept beside it. Returns rows (i, j, score, cosine, reciprocal) sorted by i, j."""
    ra, rb = neighborhood_means(a, b, csls_k, chunk) if method == "csls" else (np.zeros(len(a)), np.zeros(len(b)))
    k = max(1, min(k, len(b)))
    rows = []
    best_for_b = np.full(len(b), -np.inf)
    best_a_for_b = np.full(len(b), -1)
    for s in range(0, len(a), chunk):
        cos = a[s:s + chunk] @ b.T
        score = 2 * cos - ra[s:s + chunk, None] - rb[None, :] if method == "csls" else cos
        top = np.argpartition(-score, k - 1, axis=1)[:, :k]
        for r, targets in enumerate(top):
            for j in targets:
                rows.append((s + r, int(j), float(score[r, j]), float(cos[r, j])))
        better = score.max(axis=0) > best_for_b
        best_a_for_b[better] = s + score.argmax(axis=0)[better]
        best_for_b = np.maximum(best_for_b, score.max(axis=0))
    rows.sort(key=lambda r: (r[0], r[1]))
    return [(i, j, s, c, bool(best_a_for_b[j] == i)) for i, j, s, c in rows]


def chains(points, max_gap, min_anchors):
    """Ordered chains of anchors: each step advances on both sides (one side may stay) by at most
    max_gap units. Chains are extracted best first by total anchor score; an anchor belongs to one
    chain. points: list of (i, j, score). Returns lists of point indices in order."""
    order = sorted(range(len(points)), key=lambda p: (points[p][0], points[p][1]))
    pts = [points[p] for p in order]
    keys = [p[0] for p in pts]
    best = [p[2] for p in pts]
    back = [-1] * len(pts)
    for n, (i, j, s) in enumerate(pts):
        lo = bisect.bisect_left(keys, i - max_gap)
        for m in range(lo, n):
            pi, pj, _ = pts[m]
            if 0 <= i - pi <= max_gap and 0 <= j - pj <= max_gap and (pi, pj) != (i, j) and best[m] + s > best[n]:
                best[n], back[n] = best[m] + s, m
    used, found = set(), []
    for n in sorted(range(len(pts)), key=lambda n: -best[n]):
        chain, m = [], n
        while m != -1 and m not in used:
            chain.append(m)
            m = back[m]
        if len(chain) >= min_anchors:
            used.update(chain)
            found.append([order[m] for m in reversed(chain)])
    return found


def region(points, chain, margin, n, m):
    """The half-open box around a chain, widened by `margin` units on every side."""
    i = [points[p][0] for p in chain]
    j = [points[p][1] for p in chain]
    return max(0, min(i) - margin), min(n, max(i) + 1 + margin), max(0, min(j) - margin), min(m, max(j) + 1 + margin)


def smith_waterman(similarity, threshold, gap_open, gap_extend):
    """Local alignment of a similarity block with substitution s = similarity - threshold.

    E[i,j] = max(H[i-1,j] - gap_open, E[i-1,j] - gap_extend)   (gap in the right sequence)
    F[i,j] = max(H[i,j-1] - gap_open, F[i,j-1] - gap_extend)   (gap in the left sequence)
    H[i,j] = max(0, H[i-1,j-1] + s[i,j], E[i,j], F[i,j])
    A first gap unit costs gap_open, each further one gap_extend (gap_open >= gap_extend). Rows are
    computed in numpy: F follows from a running maximum over the row. Returns the best local
    alignment as {score, pairs [(i, j)], gaps [{side, start, length}]}, or None. A gap's side is
    the sequence whose units it skips; start indexes the first skipped unit in the block."""
    if gap_open < gap_extend:
        raise ValueError("gap_open must be at least gap_extend")
    s = similarity - threshold
    n, m = s.shape
    H = np.zeros((n + 1, m + 1))
    E = np.full((n + 1, m + 1), -np.inf)
    F = np.full((n + 1, m + 1), -np.inf)
    steps = gap_extend * np.arange(m + 1)
    for i in range(1, n + 1):
        E[i, 1:] = np.maximum(H[i - 1, 1:] - gap_open, E[i - 1, 1:] - gap_extend)
        partial = np.maximum(0, np.maximum(H[i - 1, :-1] + s[i - 1], E[i, 1:]))
        row = np.concatenate([[0.0], partial])
        # F[j] = max_{k<j} row[k] - gap_open - gap_extend (j - k - 1)
        running = np.maximum.accumulate(row + steps)
        F[i, 1:] = running[:-1] - gap_open - gap_extend * (np.arange(1, m + 1) - 1)
        H[i, 1:] = np.maximum(partial, F[i, 1:])
    best = float(H.max())
    if best <= 0:
        return None
    i, j = np.unravel_index(int(H.argmax()), H.shape)
    pairs, gaps = [], []
    while i > 0 and j > 0 and H[i, j] > 0:
        if np.isclose(H[i, j], H[i - 1, j - 1] + s[i - 1, j - 1]):
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif np.isclose(H[i, j], E[i, j]):
            # Left units skipped between two aligned pairs; the right side stays put.
            stop = i
            while True:
                opened = np.isclose(E[i, j], H[i - 1, j] - gap_open)
                i -= 1
                if opened:
                    break
            gaps.append({"side": "left", "start": i, "length": stop - i})
        else:
            stop = j
            while True:
                opened = np.isclose(F[i, j], H[i, j - 1] - gap_open)
                j -= 1
                if opened:
                    break
            gaps.append({"side": "right", "start": j, "length": stop - j})
    pairs.reverse()
    gaps.reverse()
    return {"score": best, "pairs": pairs, "gaps": gaps}


def warp(similarity, band):
    """Constrained dynamic time warping over cost 1 - similarity within a Sakoe–Chiba band of
    `band` (a fraction of the longer side). Returns {cost per step, path} over both whole spans."""
    n, m = similarity.shape
    width = max(abs(n - m), int(np.ceil(band * max(n, m))))
    cost = 1 - similarity
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0
    for i in range(1, n + 1):
        centre = int(round(i * m / n))
        for j in range(max(1, centre - width), min(m, centre + width) + 1):
            D[i, j] = cost[i - 1, j - 1] + min(D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])
    path, i, j = [], n, m
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        options = [(D[i - 1, j - 1], i - 1, j - 1), (D[i - 1, j], i - 1, j), (D[i, j - 1], i, j - 1)]
        _, i, j = min(options)
    path.reverse()
    return {"cost": float(D[n, m] / len(path)) if path else float("inf"), "path": path}


def transport(similarity, wa=None, wb=None, reg=0.05, iterations=200):
    """Entropic optimal transport (Sinkhorn) between the units of two spans, ignoring order.
    Returns {score: expected similarity under the plan, plan}."""
    n, m = similarity.shape
    wa = np.full(n, 1 / n) if wa is None else wa / wa.sum()
    wb = np.full(m, 1 / m) if wb is None else wb / wb.sum()
    K = np.exp(-(1 - similarity) / reg)
    u, v = np.ones(n), np.ones(m)
    for _ in range(iterations):
        u = wa / np.maximum(K @ v, 1e-300)
        v = wb / np.maximum(K.T @ u, 1e-300)
    plan = u[:, None] * K * v[None, :]
    return {"score": float((plan * similarity).sum()), "plan": plan}


def best_match(similarity):
    """Symmetric best-match coverage: mean over each side of its best similarity on the other."""
    return float(similarity.max(axis=1).mean()), float(similarity.max(axis=0).mean())
