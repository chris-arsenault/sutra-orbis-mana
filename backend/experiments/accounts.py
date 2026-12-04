"""REP-03: does a source-grounded account find counterparts that raw span vectors miss?

Each slice edition is segmented with the recipe defaults; a generator writes a cited account of
every segment within max_units. Accounts render as text with the text's names or with role tokens
(name masking) and are embedded. For each pair of slice editions aligned by native reference, a
segment's counterpart is the other edition's segment holding most of its aligned units; recovery
of that counterpart is measured for the pooled span vector, the named render and the masked
render. Fidelity counts the account items the check dropped for citing nothing shown."""

from itertools import permutations

import numpy as np

from ..discovery import recipe, relations
from . import common

EXPERIMENT = "REP-03"
PARAMS = {"space": "qwen3-8b-1024", "generator": recipe.ACCOUNTS["generator"],
          "max_units": recipe.ACCOUNTS["max_units"], "seed": 0}
SPACE_PARAMS = ("space",)
GENERATOR_PARAMS = ("generator",)


def run(ctx):
    seqs = common.sequences(ctx)
    spans, read, views = {}, {}, {}
    for edition, seq in seqs.items():
        spans[edition] = common.segments(ctx, edition, seq)
        read[edition] = common.accounts(ctx, seq, spans[edition], ctx.params["generator"], ctx.params["max_units"])
        for (a, b), account in read[edition].items():
            ctx.reading(ctx.key(ctx.composition(edition, seq.units[a:b], "segment:account", scale="segment")),
                        "account", account)
        views[edition] = vectors(ctx, seq, read[edition])
        items = list(read[edition].values())
        ctx.metric(edition, {"segments": len(spans[edition]), "accounts": len(items),
                             "dropped_items": sum(a["dropped"] for a in items),
                             "events_median": float(np.median([len(a["events"]) for a in items])) if items else None})
    for left, right in permutations(seqs, 2):
        truth = common.counterparts(ctx, seqs[left], seqs[right], list(read[left]), list(read[right]))
        if truth:
            ctx.metric(f"{left}>{right}", {view: common.recovery(views[left][view], views[right][view], truth)
                                           for view in ("pooled", "named", "masked")})


def vectors(ctx, seq, read):
    """Per view, {span: unit vector}."""
    spans = list(read)
    out = {"pooled": {s: seq.pooled(*s) for s in spans}}
    for view, masked in (("named", False), ("masked", True)):
        texts = [relations.render(read[s], masked) or "(no account)" for s in spans]
        out[view] = dict(zip(spans, ctx.text_vectors(texts, ctx.params["space"], "en"))) if texts else {}
    return out
