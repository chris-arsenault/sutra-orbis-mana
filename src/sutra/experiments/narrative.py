"""REP-05: do narrative chains counted from the corpus's own events predict held-out events?

The slice's documents (source sections, or editions) are split at random into a counting part and
a held-out part. Narrative counts from the counting part rank every held-out protagonist slot
given the protagonist's neighboring slots (the narrative cloze of Chambers & Jurafsky 2008).
Reported: held-out slots, the share the counts could rank at all, median rank, recall@10 and mean
reciprocal rank, beside the same measures for a frequency baseline that ranks slots by count.
Chains induced from all the slice's documents are recorded with their instances."""

import numpy as np

from ..discovery import recipe
from ..discovery.narrative import Model, cloze_ranks, protagonists
from . import common

EXPERIMENT = "REP-05"
PARAMS = {"narrative": recipe.NARRATIVE, "held_out": 0.2, "seed": 0}


def run(ctx):
    params = ctx.params["narrative"]
    documents, events, texted = [], {}, {}
    for edition in ctx.editions:
        events[edition] = ctx.events(edition)
        units = ctx.units(edition)
        texted[edition] = [u["id"] for u in units if u["text"].strip()]
        documents += recipe.documents(events[edition], {u["id"]: u["section"] for u in units}, params["document"])
    held = set(ctx.rng.choice(len(documents), int(round(ctx.params["held_out"] * len(documents))), replace=False)) \
        if documents else set()
    counting = [d for n, d in enumerate(documents) if n not in held]
    testing = [d for n, d in enumerate(documents) if n in held]
    model = Model.count(counting, params["roles"], params["window"])
    ranks = cloze_ranks(model, testing, params["roles"], params["window"])
    ctx.metric("cloze", measures(ranks))
    ctx.metric("frequency_baseline", measures(frequency_ranks(model, testing, params["roles"])))
    ctx.metric("documents", {"counting": len(counting), "held_out": len(testing), "slots": len(model.slots),
                             "pairs": len(model.pairs)})
    full = Model.count(documents, params["roles"], params["window"])
    chains = full.induce(params)
    ctx.metric("schemas", {"chains": len(chains),
                           "instances": recipe.record_schemas(ctx, full, chains, events, texted, params)})


def frequency_ranks(model, documents, roles):
    """The rank of each held-out slot among all counted slots ordered by count."""
    order = {s: n + 1 for n, s in enumerate(sorted(model.slots, key=lambda s: (-model.slots[s], s)))}
    return [order.get(slot) for events in documents for sequence in protagonists(events, roles).values()
            for slot, _ in sequence]


def measures(ranks):
    found = np.array([r for r in ranks if r is not None])
    if not len(ranks):
        return {"slots": 0}
    return {"slots": len(ranks), "ranked": round(len(found) / len(ranks), 4),
            "median_rank": float(np.median(found)) if len(found) else None,
            "recall@10": round(float(np.sum(found <= 10)) / len(ranks), 4),
            "mrr": round(float(np.sum(1 / found)) / len(ranks), 4) if len(found) else 0.0}
