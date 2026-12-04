"""REP-04: do ordered event sequences relate spans across editions independently of wording?

Accounts of each slice edition's segments (as in REP-03) give events in narrated order. Each
account's nearest accounts in other editions by rendered-text cosine are matched event by event
with affine-gap local alignment over event-vector similarity (recipe.relational). Reported per
edition pair: relations found, their coverage and role consistency, and, where the pair is
aligned by native reference, how many relations join counterparts and how many counterparts are
related. Relations are recorded as readings of the pair."""

from itertools import combinations

import numpy as np

from ..discovery import recipe, relations
from . import common

EXPERIMENT = "REP-04"
PARAMS = {"space": "qwen3-8b-1024", "generator": recipe.ACCOUNTS["generator"],
          "max_units": recipe.ACCOUNTS["max_units"], "relations": recipe.RELATIONS}
SPACE_PARAMS = ("space",)
GENERATOR_PARAMS = ("generator",)


def run(ctx):
    seqs = common.sequences(ctx)
    params = ctx.params["relations"]
    items, keys = [], {}
    for edition, seq in seqs.items():
        spans = common.segments(ctx, edition, seq)
        for span, account in common.accounts(ctx, seq, spans, ctx.params["generator"], ctx.params["max_units"]).items():
            key = ctx.key(ctx.composition(edition, seq.units[span[0]:span[1]], "segment:account", scale="segment"))
            ctx.reading(key, "account", account)
            keys[key] = (edition, span)
            items.append((key, edition, account))
    if len(items) < 2:
        ctx.metric("accounts", len(items))
        return
    renders = ctx.text_vectors([relations.render(a, params["anonymize"]) or "(no account)" for _, _, a in items],
                               ctx.params["space"], "en")
    texts = [relations.events(a, params["anonymize"]) for _, _, a in items]
    flat = sorted({t for ts in texts for t in ts})
    by_text = dict(zip(flat, ctx.text_vectors(flat, ctx.params["space"], "en"))) if flat else {}
    events = [np.asarray([by_text[t] for t in ts]).reshape(len(ts), -1) for ts in texts]
    found = recipe.relational(items, renders, events, params)
    for f in found:
        ctx.reading(f"{f['left']}~{f['right']}", "relation", f)
    ctx.metric("accounts", len(items))
    for left, right in combinations(sorted(seqs), 2):
        pair = [f for f in found if {keys[f["left"]][0], keys[f["right"]][0]} == {left, right}]
        summary = {"relations": len(pair),
                   "coverage_median": float(np.median([min(f["coverage"]) for f in pair])) if pair else None,
                   "role_consistency_median": float(np.median([f["role_consistency"] for f in pair
                                                               if f["role_consistency"] is not None] or [np.nan]))}
        spans = {e: [s for k, (x, s) in keys.items() if x == e] for e in (left, right)}
        truth = common.counterparts(ctx, seqs[left], seqs[right], spans[left], spans[right])
        if truth:
            joined = {(keys[f["left"]][1], keys[f["right"]][1]) if keys[f["left"]][0] == left
                      else (keys[f["right"]][1], keys[f["left"]][1]) for f in pair}
            summary["counterparts"] = len(truth)
            summary["relations_on_counterparts"] = sum(truth.get(a) == b for a, b in joined)
            summary["counterparts_related"] = sum((a, b) in joined for a, b in truth.items())
        ctx.metric(f"{left}~{right}", summary)
