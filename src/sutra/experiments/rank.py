"""RANK-02: which multi-view candidate and reranking strategy yields useful discoveries?

Each view ranks every query segment's candidates independently; reciprocal rank fusion combines
them; at most per_pair results are kept per work pair. Every fused candidate keeps each view's
rank and score."""

import numpy as np

from ..discovery import ranking, recipe, views
from . import common
from .views import spans

EXPERIMENT = "RANK-02"
PARAMS = {"space": "qwen3-8b-1024", "works": "other", "pool": 20, "top": 10, "per_pair": 50, "fusion_k": 60,
          "views": ["pooled", "coverage", "transport", "sequence", "local", "lexical"],
          "segment": recipe.SEGMENT,
          "view_params": {"threshold": 0.5, "gap_open": 0.3, "gap_extend": 0.1, "transport_reg": 0.05}}
SPACE_PARAMS = ("space",)


def run(ctx):
    seqs = common.sequences(ctx)
    segs = {e: spans(seq, ctx.params["segment"]) for e, seq in seqs.items()}
    ids = {e: [ctx.composition(e, seq.units[a:b], "segment", scale="segment") for a, b in segs[e]]
           for e, seq in seqs.items()}
    fused_all = []
    for a, b in common.pairs(ctx, seqs, ctx.params["works"]):
        for left, right in ((a, b), (b, a)):
            L, R = seqs[left], seqs[right]
            pooled = np.stack([R.pooled(x, y) for x, y in segs[right]])
            for qi, (qa, qb) in enumerate(segs[left]):
                pool = np.argsort(-(pooled @ L.pooled(qa, qb)))[: ctx.params["pool"]]
                scored = {int(ti): views.compare(L.vectors[qa:qb], R.vectors[segs[right][ti][0]:segs[right][ti][1]],
                                                 L.weights[qa:qb], R.weights[segs[right][ti][0]:segs[right][ti][1]],
                                                 ctx.params["view_params"], None,
                                                 (L.texts[qa:qb], R.texts[segs[right][ti][0]:segs[right][ti][1]]))
                          for ti in pool}
                rankings = {v: sorted(scored, key=lambda t: -scored[t][v]) for v in ctx.params["views"]}
                for ti, fused, ranks in ranking.reciprocal_rank_fusion(rankings, ctx.params["fusion_k"])[: ctx.params["top"]]:
                    fused_all.append({"query": ctx.key(ids[left][qi]), "target": ctx.key(ids[right][ti]),
                                      "score": fused, "scores": {**scored[ti], "fused": fused, "ranks": ranks},
                                      "works": tuple(sorted((left, right)))})
    kept = ranking.diversify(fused_all, ctx.params["per_pair"], lambda item: item["works"])
    by_query = {}
    for item in kept:
        by_query.setdefault(item["query"], []).append(item)
    for query, items in by_query.items():
        for rank, item in enumerate(sorted(items, key=lambda i: -i["score"]), 1):
            ctx.candidate(query, rank, item["target"], item["scores"])
    ctx.metric("candidates", len(kept))
