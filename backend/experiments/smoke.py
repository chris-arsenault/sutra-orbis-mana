"""Harness check: reads cached vectors and records each output kind. Supports no research claim.

Each mechanical window becomes a composition, and its nearest windows in the other editions
become ranked candidates. Run it on the smoke slice: every vector is cached, so it spends nothing,
and a paid space without --spend-limit refuses rather than embedding.
"""

import numpy as np

EXPERIMENT = "SYS-01"
PARAMS = {"space": "qwen3-8b-1024", "top": 3}
SPACE_PARAMS = ("space",)


def run(ctx):
    windows, vectors = {}, {}
    for edition in ctx.editions:
        found = ctx.vectors(edition, ctx.params["space"])
        windows[edition] = [(span, units) for span, units in ctx.windows(edition) if span in found]
        for span, units in windows[edition]:
            ctx.composition(edition, units, origin="mechanical window", scale="window", evidence={"span": span})
            vectors[span] = found[span]
    ids = list(vectors)
    matrix = np.stack([vectors[i] for i in ids])
    edition_of = {span: e for e, rows in windows.items() for span, _ in rows}
    for row, query in enumerate(ids):
        scores = matrix @ matrix[row]
        ranked = [j for j in np.argsort(-scores) if edition_of[ids[j]] != edition_of[query]][: ctx.params["top"]]
        for rank, j in enumerate(ranked, 1):
            ctx.candidate(query, rank, ids[j], {"cosine": round(float(scores[j]), 6)})
    ctx.metric("windows", {e: len(rows) for e, rows in windows.items()})
