"""REP-04: do ordered event sequences relate spans across editions independently of wording?

Narrative counts over the slice's events give the learned predicate similarity (or lemma
identity, with analogy similarity "exact"). Each slice edition's segments become event
sequences; candidates in other editions are retrieved by tf-idf over predicate lemmas and aligned
by structure mapping (recipe.relational): ordered event alignment with a one-to-one participant
mapping, an order-destroyed null and false-discovery control. Reported per edition pair:
relations, discoveries, their coverage and mapped participants, and, where the pair is aligned
by native reference, how many relations join counterparts and how many counterparts are related.
Relations are recorded as analyses of the pair."""

from itertools import combinations

import numpy as np

from ..discovery import recipe
from . import common

EXPERIMENT = "REP-04"
PARAMS = {"space": "qwen3-8b-1024", "narrative": recipe.NARRATIVE, "analogy": recipe.ANALOGY,
          "relations": recipe.RELATIONS}
SPACE_PARAMS = ("space",)


def run(ctx):
    seqs = common.sequences(ctx)
    params = ctx.params
    similar = recipe.similarity(common.narrative_model(ctx, params["narrative"]), params["analogy"])
    subjects, keys = [], {}
    for edition, seq in seqs.items():
        grouped = common.by_unit(ctx.events(edition))
        for a, b in common.segments(ctx, edition, seq):
            events = common.span_events(grouped, seq.units[a:b])
            if params["analogy"]["min_events"] <= len(events) <= params["relations"]["max_events"]:
                key = ctx.key(ctx.composition(edition, seq.units[a:b], "segment:events", scale="segment"))
                keys[key] = (edition, (a, b))
                subjects.append((key, edition, events))
    found = recipe.relational(subjects, similar, params["relations"], params["analogy"])
    for f in found:
        ctx.analysis(f"{f['left']}~{f['right']}", "relation", f)
    ctx.metric("subjects", len(subjects))
    for left, right in combinations(sorted(seqs), 2):
        pair = [f for f in found if {keys[f["left"]][0], keys[f["right"]][0]} == {left, right}]
        summary = {"relations": len(pair), "discoveries": sum(f["discovery"] for f in pair),
                   "coverage_median": float(np.median([min(f["coverage"]) for f in pair])) if pair else None,
                   "mapped_median": float(np.median([len(f["mapping"]) for f in pair])) if pair else None}
        spans = {e: [s for x, s in keys.values() if x == e] for e in (left, right)}
        truth = common.counterparts(ctx, seqs[left], seqs[right], spans[left], spans[right])
        if truth:
            joined = {(keys[f["left"]][1], keys[f["right"]][1]) if keys[f["left"]][0] == left
                      else (keys[f["right"]][1], keys[f["left"]][1]) for f in pair}
            summary["counterparts"] = len(truth)
            summary["relations_on_counterparts"] = sum(truth.get(a) == b for a, b in joined)
            summary["counterparts_related"] = sum((a, b) in joined for a, b in truth.items())
        ctx.metric(f"{left}~{right}", summary)
