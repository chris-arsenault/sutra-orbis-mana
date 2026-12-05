"""Ordered composition: adjacent agglomeration, top-down splitting and discontinuous resumption.

Nodes cover half-open unit ranges of one sequence. A hierarchy keeps every level it builds and
stops where merge evidence is weak, so it can end in several top nodes rather than one root.
"""

import heapq
from dataclasses import dataclass, field

import numpy as np

from . import lexical
from .boundaries import dispersion_cost, noise


@dataclass
class Node:
    id: int
    start: int
    stop: int
    children: tuple = ()
    evidence: dict = field(default_factory=dict)


def lexical_continuity(seq, params):
    return lexical.RareTokens(lexical.Vocabulary(seq.texts), params["rare_share"])


def agglomerate(seq, segments, gap_score, params, continuity=None):
    """Merge adjacent nodes, cheapest first, until the cheapest merge costs more than
    params["stop"] times the median initial merge cost.

    cost = Ward increase * exp(boundary_weight * z at the boundary)
                         * exp(-continuity_weight * continuity overlap of the two nodes)
                         * (1 + length_weight * log(units of the merged node))
    Continuity is rare-token overlap (lexical.RareTokens) unless participants
    (entities.Participants) are given. The Ward increase n_a n_b / (n_a + n_b) |mean_a - mean_b|^2
    uses character weights normalized to a mean of one, so pooled vectors are weighted by their
    constituents, not re-averaged."""
    scale = seq.weights.mean()
    sums = [seq.weights[a:b] @ seq.vectors[a:b] / scale for a, b in segments]
    masses = [seq.weights[a:b].sum() / scale for a, b in segments]
    nodes = [Node(i, a, b, evidence={"origin": "segment"}) for i, (a, b) in enumerate(segments)]
    types = None
    if params.get("continuity_weight"):
        continuity = continuity or lexical_continuity(seq, params)
        types = [continuity.types(a, b) for a, b in segments]
    left ={i: i - 1 if i else None for i in range(len(nodes))}
    right = {i: i + 1 if i + 1 < len(nodes) else None for i in range(len(nodes))}
    alive = set(range(len(nodes)))

    def cost(a, b):
        ma, mb = masses[a], masses[b]
        diff = sums[a] / ma - sums[b] / mb
        ward = ma * mb / (ma + mb) * float(diff @ diff)
        z = gap_score[nodes[b].start - 1] if gap_score is not None else np.nan
        boundary = float(z) if np.isfinite(z) else 0.0
        shared = continuity.overlap(types[a], types[b]) if types is not None else 0.0
        units = nodes[b].stop - nodes[a].start
        value = (ward * np.exp(params["boundary_weight"] * boundary) * np.exp(-params.get("continuity_weight", 0) * shared)
                 * (1 + params.get("length_weight", 0) * np.log(units)))
        return value, {"ward": round(ward, 6), "boundary_z": round(boundary, 4), "continuity": round(shared, 4)}

    def entry(a, b):
        value, parts = cost(a, b)
        # (cost, left node, right node) is unique per pair; the parts dict never takes part in ordering.
        return value, a, b, parts

    heap = [entry(a, a + 1) for a in range(len(nodes) - 1)]
    heapq.heapify(heap)
    initial = [h[0] for h in heap]
    threshold = params["stop"] * float(np.median(initial)) if initial else 0.0
    while heap:
        value, a, b, parts = heapq.heappop(heap)
        if a not in alive or b not in alive or right[a] != b:
            continue
        if value > threshold:
            break
        c = len(nodes)
        nodes.append(Node(c, nodes[a].start, nodes[b].stop, (a, b),
                          {"origin": "agglomeration", "cost": round(value, 6), "threshold": round(threshold, 6), **parts}))
        sums.append(sums[a] + sums[b])
        masses.append(masses[a] + masses[b])
        if types is not None:
            types.append(types[a] | types[b])
        alive -= {a, b}
        alive.add(c)
        left[c], right[c] = left[a], right[b]
        if left[c] is not None:
            right[left[c]] = c
            heapq.heappush(heap, entry(left[c], c))
        if right[c] is not None:
            left[right[c]] = c
            heapq.heappush(heap, entry(c, right[c]))
    return nodes, sorted(alive, key=lambda i: nodes[i].start)


def divide(seq, params):
    """Top-down alternative: split a range where dispersion falls most, while the fall exceeds
    params["min_gain"] times the sequence's noise scale and both parts keep min_size units."""
    cost, _ = dispersion_cost(seq)
    floor = params["min_gain"] * noise(seq)
    size = params["min_size"]
    nodes = [Node(0, 0, len(seq), evidence={"origin": "division"})]
    pending = [0]
    while pending:
        node = nodes[pending.pop()]
        a, b = node.start, node.stop
        cuts = np.arange(a + size, b - size + 1)
        if not cuts.size:
            continue
        gains = cost(a, b) - cost(np.full(cuts.size, a), cuts) - cost(cuts, b)
        best = int(np.argmax(gains))
        if gains[best] <= floor:
            continue
        node.evidence["gain"] = round(float(gains[best]), 6)
        children = []
        for start, stop in ((a, int(cuts[best])), (int(cuts[best]), b)):
            nodes.append(Node(len(nodes), start, stop, evidence={"origin": "division"}))
            children.append(len(nodes) - 1)
        node.children = tuple(children)
        pending.extend(children)
    return nodes, [0]


def resumptions(seq, segments, params, continuity=None):
    """Candidate discontinuous compositions: segment j resumes segment i across intervening
    segments. Topical similarity alone is not enough. A candidate needs
      - embedding similarity of i and j above every intervening segment's similarity to i by `margin`,
      - continuity overlap of i and j of at least `min_overlap`, above i's overlap with every
        intervening segment: evidence independent of the embedding. Continuity is shared rare
        tokens unless participants (shared entity and coreference chains) are given.
    Score = similarity - gap_cost * log(1 + intervening units). Returns candidates best first."""
    continuity = continuity or lexical_continuity(seq, params)
    means = np.stack([seq.pooled(a, b) for a, b in segments])
    types = [continuity.types(a, b) for a, b in segments]
    found = []
    for i in range(len(segments)):
        for j in range(i + 2, len(segments)):
            gap = segments[j][0] - segments[i][1]
            if gap > params["max_gap"]:
                break
            similarity = float(means[i] @ means[j])
            between = means[i + 1:j] @ means[i]
            if similarity < float(between.max()) + params["margin"]:
                continue
            shared = types[i] & types[j]
            overlap = continuity.overlap(types[i], types[j])
            inner = max(continuity.overlap(types[i], types[k]) for k in range(i + 1, j))
            if overlap < params["min_overlap"] or overlap <= inner:
                continue
            found.append({
                "first": i, "second": j, "score": round(similarity - params["gap_cost"] * np.log1p(gap), 6),
                "similarity": round(similarity, 6), "intervening_similarity": round(float(between.max()), 6),
                "overlap": round(overlap, 6), "intervening_overlap": round(inner, 6), "gap_units": gap,
                "continuity": continuity.name, "shared": continuity.describe(shared),
            })
    return sorted(found, key=lambda f: -f["score"])
