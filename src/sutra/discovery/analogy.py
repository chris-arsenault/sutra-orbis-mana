"""Structure-mapping alignment of two event sequences.

Two tellings correspond when they relate their own participants through the same sequence of
actions, whatever the participants are called (Gentner's structure mapping; Reiter 2014 aligns
event sequences of ritual and narrative descriptions in the same spirit). The alignment
alternates two steps until the participant mapping stops changing:

  1. Order: affine-gap local alignment (align.smith_waterman) of the two sequences, scoring a
     pair of events by predicate similarity scaled by (1 + role_weight * role agreement) under
     the current mapping, so agreement strengthens or weakens a predicate match but never makes
     one. Role agreement over the core roles both events fill with participants is +1 where the
     mapping sends one to the other, -1 where it sends either elsewhere, 0 where neither is
     mapped.
  2. Mapping: participants filling the same core role of aligned events are counted as
     correspondences; the one-to-one mapping with the most support is the linear assignment
     (Hungarian algorithm, scipy.optimize.linear_sum_assignment) over those counts.

The first pass has no mapping, so order rests on the predicates alone. Clause links between
aligned events that both sides share are counted as preserved structure (systematicity).
"""

from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from .align import smith_waterman

CORE = ("subj", "obj", "iobj")


def fillers(event, roles=CORE):
    """{role: chain} for the event's arguments in core roles linked to a chain (the first)."""
    out = {}
    for a in event["args"]:
        if a["role"] in roles and a["chain"] is not None:
            out.setdefault(a["role"], a["chain"])
    return out


def predicate_matrix(left, right, similar):
    return np.array([[similar(a["lemma"], b["lemma"]) for b in right] for a in left]).reshape(len(left), len(right))


def role_matrix(left, right, mapping):
    """Role agreement of every event pair under a mapping {left chain: right chain}."""
    inverse = {r: l for l, r in mapping.items()}
    lf, rf = [fillers(e) for e in left], [fillers(e) for e in right]
    out = np.zeros((len(left), len(right)))
    for i, a in enumerate(lf):
        for j, b in enumerate(rf):
            votes = []
            for role in set(a) & set(b):
                x, y = a[role], b[role]
                if mapping.get(x) == y:
                    votes.append(1.0)
                elif x in mapping or y in inverse:
                    votes.append(-1.0)
            out[i, j] = sum(votes) / len(votes) if votes else 0.0
    return out


def correspondences(left, right, pairs):
    """Counter of (left chain, right chain) filling the same core role in aligned events."""
    counts = Counter()
    for i, j in pairs:
        a, b = fillers(left[i]), fillers(right[j])
        for role in set(a) & set(b):
            counts[(a[role], b[role])] += 1
    return counts


def assign(counts):
    """The one-to-one mapping with most total support: {left chain: (right chain, support)}."""
    if not counts:
        return {}
    lefts = sorted({l for l, _ in counts}, key=str)
    rights = sorted({r for _, r in counts}, key=str)
    support = np.array([[counts.get((l, r), 0) for r in rights] for l in lefts], dtype=float)
    rows, cols = linear_sum_assignment(-support)
    return {lefts[i]: (rights[j], int(support[i, j])) for i, j in zip(rows, cols) if support[i, j] > 0}


def preserved(left, right, pairs):
    """Clause links of the left sequence whose two events align with two right events that are
    linked too (in either direction)."""
    position = {e["id"]: n for n, e in enumerate(left)}
    to_right = dict(pairs)
    right_links = {(e["id"], link["to"]) for e in right for link in e["links"]}
    right_ids = [e["id"] for e in right]
    count = 0
    for i, e in enumerate(left):
        for link in e["links"]:
            k = position.get(link["to"])
            if i in to_right and k in to_right:
                a, b = right_ids[to_right[i]], right_ids[to_right[k]]
                count += (a, b) in right_links or (b, a) in right_links
    return count


def align(left, right, similar, params):
    """Align two event sequences (lists of event dicts in text order). similar(lemma, lemma)
    gives predicate similarity in [0, 1]. Returns None when either side has fewer than
    params["min_events"] events or nothing aligns; else pairs [(i, j, score)], gaps, raw and per
    pair scores, coverage of each side, the participant mapping [(left chain, right chain,
    support)], iterations, whether the mapping reached a fixed point, preserved links and the
    final score matrix under "matrix" (for nulls; callers drop it before recording)."""
    if min(len(left), len(right)) < params["min_events"]:
        return None
    predicates = predicate_matrix(left, right, similar)
    mapping, converged, local = {}, False, None
    for iteration in range(1, params["iterations"] + 1):
        agreement = role_matrix(left, right, {k: v for k, (v, _) in mapping.items()})
        score = predicates * (1 + params["role_weight"] * agreement)
        local = smith_waterman(score, params["threshold"], params["gap_open"], params["gap_extend"])
        if not local:
            return None
        found = assign(correspondences(left, right, local["pairs"]))
        if {k: v for k, (v, _) in found.items()} == {k: v for k, (v, _) in mapping.items()}:
            mapping, converged = found, True
            break
        mapping = found
    pairs = local["pairs"]
    gaps = [{"side": g["side"], "start": int(g["start"]), "length": int(g["length"])} for g in local["gaps"]]
    return {"pairs": [[int(i), int(j), round(float(score[i, j]), 6)] for i, j in pairs], "gaps": gaps,
            "score": round(float(local["score"]), 6), "normalized": round(float(local["score"]) / len(pairs), 6),
            "coverage": [round(len({i for i, _ in pairs}) / len(left), 4), round(len({j for _, j in pairs}) / len(right), 4)],
            "mapping": sorted([[l, r, s] for l, (r, s) in mapping.items()], key=lambda m: (-m[2], str(m[0]))),
            "iterations": iteration, "converged": converged, "preserved_links": preserved(left, right, pairs),
            "matrix": score}


def shuffled_scores(score, params, rng, shuffles):
    """Smith–Waterman maxima of the final score matrix with the right sequence's order shuffled:
    the order-destroyed null of the same events under the same mapping."""
    out = []
    for _ in range(shuffles):
        found = smith_waterman(score[:, rng.permutation(score.shape[1])], params["threshold"], params["gap_open"],
                               params["gap_extend"])
        out.append(found["score"] if found else 0.0)
    return out
