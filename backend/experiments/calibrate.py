"""RANK-01: can calibration reduce boilerplate and duplicate dominance?

Per edition pair: hubness (k-occurrence skew) of raw-cosine against CSLS anchors, the background
similarity at the configured quantile, and how many alignments survive their nulls and false-
discovery control."""

from ..discovery import align, calibration, recipe
from . import common

EXPERIMENT = "RANK-01"
PARAMS = {"space": "qwen3-8b-1024", "works": "other", "k": 10, **recipe.ALIGN}
SPACE_PARAMS = ("space",)


def run(ctx):
    seqs = common.sequences(ctx)
    for a, b in common.pairs(ctx, seqs, ctx.params["works"]):
        left, right = seqs[a], seqs[b]
        summary = {}
        for method in ("cosine", "csls"):
            targets = [j for _, j, _, _, _ in align.anchors(left.vectors, right.vectors, ctx.params["k"], method)]
            summary[f"hubness_{method}"] = round(calibration.k_occurrence_skew(targets, len(right)), 4)
            summary[f"distinct_targets_{method}"] = len(set(targets))
        summary["background"] = round(calibration.background(left.vectors, right.vectors,
                                                             ctx.params["background_quantile"], ctx.rng), 4)
        found = recipe.comparative(left, right, recipe.pair_anchors(left, right, ctx.params["anchors_k"],
                                                                    ctx.params["anchor_method"]), ctx.params)
        summary["alignments"] = len(found)
        summary["discoveries"] = sum(f["discovery"] for f in found)
        ctx.metric(f"{a}~{b}", summary)
