"""Shared pieces of experiment modules: sequences, references, summaries and accounts."""

from collections import Counter
from itertools import combinations

import numpy as np

from ..discovery import boundaries, metrics, readings, recipe


def segments(ctx, edition, seq):
    """The edition's segments under the recipe defaults, with its participants where extracted."""
    return recipe.intrinsic(seq, participants=ctx.participants(edition, seq.units)).segments


def accounts(ctx, seq, spans, spec, max_units):
    """{span: account} for the spans of at most max_units, read by a declared generator."""
    kept = [(a, b) for a, b in spans if b - a <= max_units]
    tasks = [readings.account(list(zip(seq.units[a:b], seq.texts[a:b]))) for a, b in kept]
    return dict(zip(kept, ctx.generate(spec, tasks) if tasks else []))


def counterparts(ctx, left, right, left_spans, right_spans):
    """{left span: right span} where the right span holds most of the units aligned by native
    reference with the left span's units; spans without aligned units have none."""
    mapping = ctx.aligned(left.edition, right.edition)
    where = {u: i for i, u in enumerate(right.units)}
    owner = {}
    for n, (a, b) in enumerate(right_spans):
        for k in range(a, b):
            owner[k] = n
    out = {}
    for a, b in left_spans:
        hits = Counter(owner[where[t]] for u in left.units[a:b] for t in mapping.get(u, ()) if t in where)
        if hits:
            out[(a, b)] = right_spans[hits.most_common(1)[0][0]]
    return out


def recovery(left_vectors, right_vectors, truth, ks=(1, 5)):
    """Rank of each left item's true right item by cosine: recall@k and mean reciprocal rank.
    left_vectors/right_vectors map item -> unit vector; truth maps left item -> right item."""
    rights = list(right_vectors)
    matrix = np.asarray([right_vectors[r] for r in rights])
    ranks = []
    for left, right in truth.items():
        if left in left_vectors and right in right_vectors:
            sims = matrix @ left_vectors[left]
            ranks.append(int((sims > sims[rights.index(right)]).sum()) + 1)
    if not ranks:
        return {"queries": 0}
    ranks = np.array(ranks)
    return {"queries": len(ranks), **{f"recall@{k}": round(float(np.mean(ranks <= k)), 4) for k in ks},
            "mrr": round(float(np.mean(1 / ranks)), 4), "candidates": len(rights)}


def sequences(ctx):
    return {e: ctx.sequence(e, ctx.params["space"]) for e in ctx.editions}


def section_cuts(seq):
    """Gaps where the source's own divisions change: a reference to compare with, not the truth."""
    return [k for k, (a, b) in enumerate(zip(seq.sections, seq.sections[1:])) if a != b]


def lengths(spans):
    sizes = np.array([b - a for a, b in spans]) if spans else np.zeros(1)
    return {"count": len(spans), "median": float(np.median(sizes)), "p10": float(np.percentile(sizes, 10)),
            "p90": float(np.percentile(sizes, 90)), "max": int(sizes.max())}


def against_sections(seq, cuts, tolerance):
    """Boundary agreement with source divisions, with the reference size, so a reader sees what
    'agreement' rests on."""
    reference = section_cuts(seq)
    if not reference:
        return {"reference": 0}
    scores = metrics.boundary_scores(cuts, reference, tolerance)
    scores["pk"] = metrics.pk(cuts, reference, len(seq))
    scores["window_diff"] = metrics.window_diff(cuts, reference, len(seq))
    scores["span_agreement"] = metrics.span_agreement(boundaries.segments(cuts, len(seq)),
                                                      boundaries.segments(reference, len(seq)))
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in scores.items()}


def pairs(ctx, seqs, works="other"):
    """Edition pairs to compare: different works by default; 'all' includes translations of one work."""
    found = []
    for a, b in combinations(sorted(seqs), 2):
        row = ctx._db.execute("SELECT (SELECT work FROM editions WHERE id=?)=(SELECT work FROM editions WHERE id=?)",
                              (a, b)).fetchone()[0]
        if works == "all" or not row:
            found.append((a, b))
    return found
