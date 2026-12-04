"""REP-01 and REP-02: which span representation captures shared content best?

Segments every edition, retrieves each segment's top candidates in the other editions by pooled
vector, then scores every candidate under every view (pooled, direct whole-span embedding when
direct_space is set, coverage, transport, ordered, sequence, local, lexical). Each candidate row
keeps all scores; metrics report how far the views agree on ranking."""

import numpy as np

from ..discovery import recipe, signals, boundaries, views
from . import common

EXPERIMENT = "REP-01"
PARAMS = {"space": "qwen3-8b-1024", "direct_space": None, "works": "other", "top": 10, "segment": recipe.SEGMENT,
          "view_params": {"threshold": 0.5, "gap_open": 0.3, "gap_extend": 0.1, "transport_reg": 0.05}}
SPACE_PARAMS = ("space", "direct_space")


def spans(seq, params):
    score, _ = signals.evidence(seq, params)
    if params["method"] == "pelt":
        cuts, _ = boundaries.pelt(seq, params["penalty"], params["min_size"])
    else:
        cuts, _ = boundaries.peaks(score, params["min_prominence"], params["min_distance"], params["min_size"])
    return boundaries.segments(cuts, len(seq))


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1]) if len(a) > 2 else None


def run(ctx):
    seqs = common.sequences(ctx)
    segs = {e: spans(seq, ctx.params["segment"]) for e, seq in seqs.items()}
    ids = {e: [ctx.composition(e, seq.units[a:b], "segment", scale="segment") for a, b in segs[e]]
           for e, seq in seqs.items()}
    direct = {}
    if ctx.params["direct_space"]:
        for e, seq in seqs.items():
            texts = ["\n".join(seq.texts[a:b]) for a, b in segs[e]]
            direct[e] = ctx.text_vectors(texts, ctx.params["direct_space"], ctx.language(e))
    agreement = []
    for a, b in common.pairs(ctx, seqs, ctx.params["works"]):
        for left, right in ((a, b), (b, a)):
            L, R = seqs[left], seqs[right]
            pooled = np.stack([L.pooled(x, y) for x, y in segs[left]]), np.stack([R.pooled(x, y) for x, y in segs[right]])
            similarity = pooled[0] @ pooled[1].T
            for qi, (qa, qb) in enumerate(segs[left]):
                top = np.argsort(-similarity[qi])[: ctx.params["top"]]
                rows = []
                for ti in top:
                    ta, tb = segs[right][ti]
                    scores = views.compare(L.vectors[qa:qb], R.vectors[ta:tb], L.weights[qa:qb], R.weights[ta:tb],
                                           ctx.params["view_params"],
                                           (direct[left][qi], direct[right][ti]) if direct else None,
                                           (L.texts[qa:qb], R.texts[ta:tb]))
                    rows.append((ti, scores))
                for rank, (ti, scores) in enumerate(rows, 1):
                    ctx.candidate(ctx.key(ids[left][qi]), rank, ctx.key(ids[right][ti]), scores, ranking=f"pooled in {right}")
                if len(rows) > 2:
                    base = [s["pooled"] for _, s in rows]
                    agreement.append({v: spearman(base, [s[v] for _, s in rows]) for v in rows[0][1] if v != "pooled"})
    if agreement:
        ctx.metric("rank_agreement_with_pooled", {v: round(float(np.nanmean([a[v] for a in agreement
                                                                           if a[v] is not None])), 4)
                                                  for v in agreement[0]})
