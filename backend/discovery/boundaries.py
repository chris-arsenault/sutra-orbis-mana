"""Choosing boundaries: local peaks of the gap score, or penalized optimal partitioning.

A boundary is a gap index k (between units k and k+1). Segments are half-open unit ranges.
"""

import numpy as np


def prominence(score, k):
    """Height of peak k above the higher of the lowest points separating it from a higher
    value, the sequence end or a gap without evidence, on each side."""
    height = score[k]
    bases = []
    for step in (-1, 1):
        lowest, j = height, k + step
        while 0 <= j < len(score) and np.isfinite(score[j]) and not score[j] > height:
            lowest = min(lowest, score[j])
            j += step
        bases.append(lowest)
    return height - max(bases)


def peaks(score, min_prominence, min_distance, min_size):
    """Local maxima with at least `min_prominence`, then non-maximum suppression: accept by
    descending score, at least `min_distance` gaps from an accepted boundary and leaving
    segments of at least `min_size` units. nan gaps never peak."""
    n = len(score) + 1
    values = np.where(np.isfinite(score), score, -np.inf)
    found = []
    for k in range(len(values)):
        if not np.isfinite(values[k]):
            continue
        left = values[k - 1] if k else -np.inf
        right = values[k + 1] if k + 1 < len(values) else -np.inf
        if values[k] >= left and values[k] > right:
            p = prominence(values, k)
            if p >= min_prominence:
                found.append((values[k], k, p))
    chosen, details = [], {}
    for value, k, p in sorted(found, key=lambda f: (-f[0], f[1])):
        if k + 1 < min_size or n - (k + 1) < min_size:
            continue
        if all(abs(k - c) >= max(min_distance, min_size) for c in chosen):
            chosen.append(k)
            details[k] = {"score": round(float(value), 4), "prominence": round(float(p), 4)}
    return sorted(chosen), details


def dispersion_cost(seq):
    """Weighted within-segment dispersion C(a,b) = sum w|v|^2 - |sum w v|^2 / sum w, from prefix sums."""
    vectors, weights = seq.vectors, seq.weights
    total = np.vstack([np.zeros(vectors.shape[1]), np.cumsum(weights[:, None] * vectors, axis=0)])
    mass = np.concatenate([[0.0], np.cumsum(weights)])
    square = np.concatenate([[0.0], np.cumsum(weights * np.einsum("ij,ij->i", vectors, vectors))])

    def cost(a, b):
        a = np.asarray(a)
        m = mass[b] - mass[a]
        s = total[b] - total[a]
        return square[b] - square[a] - np.einsum("...j,...j->...", s, s) / np.where(m > 0, m, 1)

    return cost, mass


def noise(seq):
    """A scale for penalties: the weighted dispersion per unit of adjacent pairs, robust to boundaries."""
    if len(seq) < 2:
        return 1.0
    diffs = 0.5 * np.einsum("ij,ij->i", np.diff(seq.vectors, axis=0), np.diff(seq.vectors, axis=0))
    return float(np.median(diffs)) * float(np.median(seq.weights)) or 1e-6


def pelt(seq, penalty_scale, min_size):
    """Penalized optimal partitioning minimizing total dispersion plus a penalty per segment,
    with PELT pruning (Killick et al. 2012). The penalty is penalty_scale * log(n) times the
    sequence's noise scale, so it is comparable across editions."""
    n = len(seq)
    if n < 2 * min_size:
        return [], {}
    cost, _ = dispersion_cost(seq)
    penalty = penalty_scale * np.log(n) * noise(seq)
    best = np.full(n + 1, np.inf)
    best[0] = -penalty
    previous = np.zeros(n + 1, dtype=int)
    candidates = np.array([0])
    for t in range(min_size, n + 1):
        usable = candidates[t - candidates >= min_size]
        if usable.size:
            values = best[usable] + cost(usable, t) + penalty
            i = int(np.argmin(values))
            best[t], previous[t] = values[i], usable[i]
            # Prune starts that can no longer begin an optimal last segment.
            keep = best[usable] + cost(usable, t) <= best[t]
            candidates = np.concatenate([usable[keep], candidates[t - candidates < min_size]])
        if t + min_size <= n:
            candidates = np.append(candidates, t)
    cuts, t = [], n
    while t > 0:
        t = previous[t]
        if t > 0:
            cuts.append(t - 1)
    cuts.sort()
    gains = {k: round(float(cost(_start(cuts, k), _stop(cuts, k, n)) - cost(_start(cuts, k), k + 1)
                            - cost(k + 1, _stop(cuts, k, n))), 6) for k in cuts}
    return cuts, {k: {"dispersion_gain": gains[k], "penalty": round(float(penalty), 6)} for k in cuts}


def _start(cuts, k):
    before = [c for c in cuts if c < k]
    return before[-1] + 1 if before else 0


def _stop(cuts, k, n):
    after = [c for c in cuts if c > k]
    return after[0] + 1 if after else n


def segments(cuts, n):
    """Half-open unit ranges between boundaries."""
    edges = [0] + [k + 1 for k in sorted(cuts)] + [n]
    return list(zip(edges, edges[1:]))
