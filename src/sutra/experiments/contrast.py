"""DIFF-01: can meaningful contrasts be identified independently of similarity?

For each pair of slice editions aligned by native reference, segments and their counterparts
(the other edition's segment holding most of their aligned units) are the paired condition; each
segment against a randomly drawn non-counterpart segment of the other edition is the control.
Each pair's events are aligned by structure mapping and its differences computed
(recipe.compare), in both orders. Reported per condition: pairs aligned, aligned events and
coverage, differences by kind, and swap symmetry: how often the two orders give the same aligned
event pairs and the same differences by kind. Analyses are recorded per pair."""

from collections import Counter
from itertools import combinations

import numpy as np

from ..discovery import recipe
from ..discovery.contrast import summary
from . import common

EXPERIMENT = "DIFF-01"
PARAMS = {"space": "qwen3-8b-1024", "narrative": recipe.NARRATIVE, "analogy": recipe.ANALOGY, "pairs": 20, "seed": 0}
SPACE_PARAMS = ("space",)


def run(ctx):
    seqs = common.sequences(ctx)
    similar = recipe.similarity(common.narrative_model(ctx, ctx.params["narrative"]), ctx.params["analogy"])
    spans, grouped = {}, {}
    for e, seq in seqs.items():
        grouped[e] = common.by_unit(ctx.events(e))
        spans[e] = common.segments(ctx, e, seq)
    for left, right in combinations(sorted(seqs), 2):
        truth = common.counterparts(ctx, seqs[left], seqs[right], spans[left], spans[right])
        if not truth:
            continue
        chosen = sorted(truth)
        if len(chosen) > ctx.params["pairs"]:
            chosen = [chosen[i] for i in sorted(ctx.rng.choice(len(chosen), ctx.params["pairs"], replace=False))]
        conditions = {"counterpart": [(s, truth[s]) for s in chosen], "control": []}
        for s in chosen:
            others = [t for t in spans[right] if t != truth[s]]
            if others:
                conditions["control"].append((s, others[int(ctx.rng.integers(len(others)))]))
        ctx.metric(f"{left}~{right}", {condition: compare(ctx, seqs, grouped, similar, left, right, pairs)
                                       for condition, pairs in conditions.items()})


def compare(ctx, seqs, grouped, similar, left, right, pairs):
    kinds, aligned, coverage, symmetric, compared = Counter(), [], [], 0, 0
    for a, b in pairs:
        sides = [common.span_events(grouped[e], seqs[e].units[x:y]) for e, (x, y) in ((left, a), (right, b))]
        forward = recipe.compare(sides[0], sides[1], similar, ctx.params["analogy"])
        backward = recipe.compare(sides[1], sides[0], similar, ctx.params["analogy"])
        if forward is None:
            continue
        compared += 1
        keys = [ctx.key(ctx.composition(e, seqs[e].units[x:y], "segment:contrast", scale="segment"))
                for e, (x, y) in ((left, a), (right, b))]
        ctx.analysis("~".join(keys), "contrast", forward)
        kinds.update(summary(forward["differences"]))
        aligned.append(len(forward["pairs"]))
        coverage.append(min(forward["coverage"]))
        if backward is not None:
            mirrored = sorted((j, i) for i, j, _ in backward["pairs"]) == sorted((i, j) for i, j, _ in forward["pairs"])
            symmetric += mirrored and summary(backward["differences"]) == summary(forward["differences"])
    return {"pairs": len(pairs), "aligned": compared, "differences": dict(kinds),
            "aligned_events_median": float(np.median(aligned)) if aligned else None,
            "coverage_median": float(np.median(coverage)) if coverage else None,
            "swap_symmetric": round(symmetric / compared, 4) if compared else None}
