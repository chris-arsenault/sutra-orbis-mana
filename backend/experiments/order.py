"""ALIGN-02: does sequence matching capture progression rather than topic?

For each alignment the comparative procedure finds, compares its score with its own order-shuffled
nulls, and scores the two aligned spans under the order-free and order-aware views, also after
shuffling one side. Each comparison is a candidate row with every view's score."""

import numpy as np

from ..discovery import metrics, recipe, views
from . import common

EXPERIMENT = "ALIGN-02"
PARAMS = {"space": "qwen3-8b-1024", "works": "other", **recipe.ALIGN}
SPACE_PARAMS = ("space",)


def run(ctx):
    seqs = common.sequences(ctx)
    degradation, order_gain = [], []
    for a, b in common.pairs(ctx, seqs, ctx.params["works"]):
        left, right = seqs[a], seqs[b]
        for f in recipe.comparative(left, right, recipe.pair_anchors(left, right, ctx.params["anchors_k"],
                                                                     ctx.params["anchor_method"]), ctx.params):
            aid, lc, rc = recipe.record_alignment(ctx, left, right, f, "smith-waterman")
            la, lb = f["left"]
            ra, rb = f["right"]
            A, B = left.vectors[la:lb], right.vectors[ra:rb]
            shuffled = B[ctx.rng.permutation(len(B))]
            scores = {"ordered": views.compare(A, B, left.weights[la:lb], right.weights[ra:rb]),
                      "shuffled": views.compare(A, shuffled)}
            ctx.candidate(ctx.key(lc), 1, ctx.key(rc), scores, ranking=f"alignment {aid}")
            if f["shuffled"]["mean"] is not None:
                degradation.append(metrics.shuffle_degradation(f["score"], [f["shuffled"]["mean"]]))
            order_gain.append(scores["ordered"]["sequence"] - scores["shuffled"]["sequence"])
    ctx.metric("alignments", len(order_gain))
    ctx.metric("shuffle_degradation_median", float(np.median(degradation)) if degradation else None)
    ctx.metric("sequence_gain_over_shuffled_median", float(np.median(order_gain)) if order_gain else None)
