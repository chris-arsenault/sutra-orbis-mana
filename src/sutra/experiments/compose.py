"""COMP-01: can ordered joining recover coherent hierarchical spans?

Segments, then adjacent agglomeration (or top-down division) over them, recorded with every
level and its containment. Reports node counts, the spans of the top nodes and their agreement
with source divisions."""

from ..discovery import boundaries, metrics, recipe
from . import common

EXPERIMENT = "COMP-01"
PARAMS = {"space": "qwen3-8b-1024", "segment": recipe.SEGMENT, "compose": recipe.COMPOSE}
SPACE_PARAMS = ("space",)


def run(ctx):
    for edition, seq in common.sequences(ctx).items():
        result = recipe.intrinsic(seq, ctx.params["segment"], ctx.params["compose"], {"enabled": False},
                                  participants=ctx.participants(edition, seq.units))
        recipe.record_intrinsic(ctx, seq, result, ctx.params["segment"]["method"])
        tops = [(result.nodes[t].start, result.nodes[t].stop) for t in result.tops]
        reference = common.section_cuts(seq)
        ctx.metric(edition, {
            "segments": common.lengths(result.segments), "top_nodes": common.lengths(tops),
            "merged_nodes": sum(bool(n.children) for n in result.nodes),
            "tops_against_sections": metrics.span_agreement(tops, boundaries.segments(reference, len(seq)))
            if reference else None,
        })
