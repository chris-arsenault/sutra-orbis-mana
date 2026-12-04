"""Shared pieces of experiment modules: sequences, references and summaries."""

from itertools import combinations

import numpy as np

from ..discovery import boundaries, metrics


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
