"""ALIGN-01: can unknown larger parallels be discovered independently of precomputed spans?

For every edition pair in the slice: anchors (CSLS top-k both ways), chains, Smith–Waterman in
each chain's region, shuffled and unrelated nulls, false-discovery control. With exhaustive_k set,
the same procedure with many more anchors per unit is the reference for pruning recall."""

from ..discovery import metrics, ranking, recipe
from . import common

EXPERIMENT = "ALIGN-01"
PARAMS = {"space": "qwen3-8b-1024", "works": "other", "exhaustive_k": 0, "match_iou": 0.5, **recipe.ALIGN}
SPACE_PARAMS = ("space",)


def run(ctx):
    seqs = common.sequences(ctx)
    params = ctx.params
    for a, b in common.pairs(ctx, seqs, params["works"]):
        left, right = seqs[a], seqs[b]
        found = recipe.comparative(left, right, recipe.pair_anchors(left, right, params["anchors_k"],
                                                                    params["anchor_method"]), params)
        for f in found:
            recipe.record_alignment(ctx, left, right, f, "smith-waterman")
        summary = {"alignments": len(found), "discoveries": sum(f["discovery"] for f in found),
                   "pairs_median": sorted(len(f["pairs"]) for f in found)[len(found) // 2] if found else 0}
        if params["exhaustive_k"]:
            reference = recipe.comparative(left, right, recipe.pair_anchors(left, right, params["exhaustive_k"],
                                                                            params["anchor_method"]), params)
            matched = [r["key"] for r in reference if any(
                ranking.interval_iou(r["left"], f["left"]) >= params["match_iou"]
                and ranking.interval_iou(r["right"], f["right"]) >= params["match_iou"] for f in found)]
            summary["pruning_recall"] = metrics.pruning_recall(matched, [r["key"] for r in reference])
            summary["exhaustive_alignments"] = len(reference)
        ctx.metric(f"{a}~{b}", summary)
