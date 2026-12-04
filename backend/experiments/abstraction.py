"""REP-03: does an abstraction of a span's extracted events find counterparts that raw span
vectors miss?

Each slice edition is segmented with the recipe defaults. A segment's events (predicate lemmas
with their arguments, from the entities stage) render as text with the participants' labels or
with role tokens in order of first appearance (name masking), and the renders are embedded. For
each pair of slice editions aligned by native reference, a segment's counterpart is the other
edition's segment holding most of its aligned units; recovery of that counterpart is measured
for the pooled span vector, the named render and the masked render. Segments without events
take no part."""

from itertools import permutations

from ..discovery.events import render
from . import common

EXPERIMENT = "REP-03"
PARAMS = {"space": "qwen3-8b-1024", "min_events": 2}
SPACE_PARAMS = ("space",)


def run(ctx):
    seqs = common.sequences(ctx)
    spans, views = {}, {}
    for edition, seq in seqs.items():
        grouped, labels = common.by_unit(ctx.events(edition)), common.labels(ctx, edition)
        found = {(a, b): common.span_events(grouped, seq.units[a:b]) for a, b in common.segments(ctx, edition, seq)}
        spans[edition] = {s: ev for s, ev in found.items() if len(ev) >= ctx.params["min_events"]}
        views[edition] = vectors(ctx, seq, spans[edition], labels)
        ctx.metric(edition, {"segments": len(found), "with_events": len(spans[edition])})
    for left, right in permutations(seqs, 2):
        truth = common.counterparts(ctx, seqs[left], seqs[right], list(spans[left]), list(spans[right]))
        if truth:
            ctx.metric(f"{left}>{right}", {view: common.recovery(views[left][view], views[right][view], truth)
                                           for view in ("pooled", "named", "masked")})


def vectors(ctx, seq, spans, labels):
    """Per view, {span: unit vector}."""
    keys = list(spans)
    out = {"pooled": {s: seq.pooled(*s) for s in keys}}
    for view, masked in (("named", False), ("masked", True)):
        texts = [render(spans[s], labels, masked) for s in keys]
        out[view] = dict(zip(keys, ctx.text_vectors(texts, ctx.params["space"], "en"))) if texts else {}
    return out
