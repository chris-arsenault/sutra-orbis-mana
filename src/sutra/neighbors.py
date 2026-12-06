"""Exact nearest neighbors across traditions and works, recomputed incrementally.

A pure function over unit vectors: the corpus job's neighbors task and the local graph build both
use it, and unit tests run it on small matrices.
"""

import numpy as np

NEIGHBORS = 3
# float32 cosines of unit vectors err by well under 1e-5; candidates this close to the k-th are rescored exactly.
MARGIN = 1e-5


class Space:
    """Item vectors with tradition and work codes for eligibility masks."""

    def __init__(self, ids, editions, works, traditions, matrix):
        self.ids = list(ids)
        self.position = {key: n for n, key in enumerate(self.ids)}
        self.edition = dict(zip(self.ids, editions))
        self.matrix = np.asarray(matrix, dtype="<f4")
        _, self.works = np.unique(np.asarray(works, dtype=object).astype(str), return_inverse=True)
        _, self.traditions = np.unique(np.asarray(traditions, dtype=object).astype(str), return_inverse=True)

    def best(self, queries, targets, k=NEIGHBORS):
        """Top neighbors of each query among targets of another tradition and another work.

        float32 products differ in the last bits with the shape of the target matrix, so the
        float32 pass only gathers candidates within MARGIN of the k-th score. Those are rescored in
        float64 and ranked by (score, target id), so a partial recomputation selects and scores the
        same neighbors as a full one."""
        queries, targets = np.asarray(queries, int), np.asarray(targets, int)
        result = {}
        if not len(targets):
            return {int(q): [] for q in queries}
        target_matrix = self.matrix[targets].T
        k = min(k, len(targets))
        for start in range(0, len(queries), 256):
            block = queries[start : start + 256]
            scores = self.matrix[block] @ target_matrix
            scores[
                (self.traditions[block, None] == self.traditions[targets])
                | (self.works[block, None] == self.works[targets])
            ] = -np.inf
            top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
            kth = scores[np.arange(len(block))[:, None], top].min(axis=1)
            for row, q in enumerate(block):
                pool = np.flatnonzero(np.isfinite(scores[row]) & (scores[row] >= kth[row] - MARGIN))
                exact = self.matrix[targets[pool]].astype(np.float64) @ self.matrix[q].astype(np.float64)
                chosen = sorted(range(len(pool)), key=lambda t: (-exact[t], self.ids[targets[pool[t]]]))[:k]
                result[int(q)] = [(self.ids[targets[pool[t]]], round(float(exact[t]), 9)) for t in chosen]
        return result


def merge(old, new, k=NEIGHBORS):
    """Combine two ranked neighbor lists under the same ordering as Space.best."""
    return sorted({t: s for t, s in old + new}.items(), key=lambda h: (-h[1], h[0]))[:k]


def update(space, changed, previous, k=NEIGHBORS):
    """Every item's neighbors, as {item index: [(target id, cosine)]}, and statistics.

    `previous` maps item id to its stored (target, score) list, or is None for a full build.
    `changed` names editions whose vectors changed since `previous` was computed."""
    everything = np.arange(len(space.ids))
    if previous is None:
        return space.best(everything, everything, k), {"recomputed": len(space.ids), "merged": 0}
    moved = [n for n, key in enumerate(space.ids) if space.edition[key] in changed]
    recompute, merged = set(moved), []
    for n, key in enumerate(space.ids):
        if n in recompute:
            continue
        hits = previous.get(key)
        # An item is recomputed when it is new or one of its neighbors changed or disappeared.
        if hits is None or any(t not in space.position or space.edition[t] in changed for t, _ in hits):
            recompute.add(n)
        else:
            merged.append(n)
    picks = space.best(sorted(recompute), everything, k)
    if moved and merged:
        fresh = space.best(merged, moved, k)
        for q in merged:
            picks[q] = merge(previous[space.ids[q]], fresh[q], k)
    else:
        for q in merged:
            picks[q] = previous[space.ids[q]]
    return picks, {"recomputed": len(recompute), "merged": len(merged)}
