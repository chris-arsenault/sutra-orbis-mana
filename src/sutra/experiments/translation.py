"""COMP-04: do participant threads read from a machine translation agree with threads read from a
published translation of the same original?

For each slice edition outside English with an English slice edition aligned by native reference
(its published translation), the original's participants are those the corpus job's linguistics
task read from its Claude translation, and threads follow them. Each machine thread is carried
through the reference alignment onto the published translation and scored by its best unit
Jaccard with that edition's own threads. With a model, each machine-translated unit is compared
with its published counterpart against random published units. An original without a loaded
translation and a parse of it fails before the run: translate it in a Claude Code session
(src/sutra/translation.md) and run the corpus job first.
"""

import numpy as np

from ..discovery import recipe
from ..discovery.entities import members_of, threads
from ..recording import ContractError

EXPERIMENT = "COMP-04"
PARAMS = {"threads": recipe.THREADS, "space": None, "controls": 20, "seed": 0}
SPACE_PARAMS = ("space",)
# The language the linguistics task reads natively; other editions are read through a translation.
NATIVE = "en"


def pairs(ctx):
    """(original, published translation) pairs of the slice, aligned by native reference."""
    return [(original, published) for original in ctx.editions if ctx.language(original) != NATIVE
            for published in ctx.editions
            if ctx.language(published) == NATIVE and ctx.aligned(original, published)]


def check(ctx):
    for original in sorted({o for o, _ in pairs(ctx)}):
        if not ctx.translations(original) or ctx.parse_layer(original) != "translation":
            raise ContractError(f"{original} needs a loaded Claude translation and its linguistics parse")


def run(ctx):
    for original, published in pairs(ctx):
        ctx.metric(f"{original}>{published}", compare(ctx, original, published))


def compare(ctx, original, published):
    texts = ctx.translations(original)
    machine_participants = ctx.participants(original)
    texted = machine_participants.units
    machine = threads(machine_participants, ctx.params["threads"])
    human = ctx.participants(published)
    summary = {"units": len(texted), "translated_units": sum(u in texts for u in texted),
               "chains": len(machine_participants.labels), "machine_threads": len(machine)}
    if human is not None:
        reference = [set(members_of(t, human.units)[0]) for t in threads(human, ctx.params["threads"])]
        mapping = ctx.aligned(original, published)
        best = []
        for t in machine:
            carried = {v for u in members_of(t, texted)[0] for v in mapping.get(u, ())}
            best.append(max((len(carried & r) / len(carried | r) for r in reference), default=0.0) if carried else 0.0)
        summary.update(published_threads=len(reference),
                       jaccard_median=round(float(np.median(best)), 4) if best else None,
                       jaccard_above_half=sum(b > 0.5 for b in best))
    if ctx.params["space"]:
        summary["unit_agreement"] = agreement(ctx, original, published, texts)
    return summary


def agreement(ctx, original, published, texts):
    """Cosine of each machine-translated unit with its published counterparts' text, against
    random published units."""
    mapping = ctx.aligned(original, published)
    target = {u["id"]: u["text"] for u in ctx.units(published) if u["text"].strip()}
    pairs_ = [(texts[u], " ".join(target[v] for v in vs if v in target)) for u, vs in mapping.items()
              if u in texts and any(v in target for v in vs)]
    if not pairs_:
        return None
    pool = list(target.values())
    controls = [pool[int(i)] for i in ctx.rng.integers(0, len(pool), ctx.params["controls"])]
    distinct = sorted({t for pair in pairs_ for t in pair} | set(controls))
    vectors = dict(zip(distinct, ctx.text_vectors(distinct, ctx.params["space"], "en")))
    observed = np.array([vectors[a] @ vectors[b] for a, b in pairs_])
    control = np.array([np.mean([vectors[a] @ vectors[c] for c in controls]) for a, _ in pairs_])
    return {"pairs": len(pairs_), "median": round(float(np.median(observed)), 4),
            "control_median": round(float(np.median(control)), 4),
            "above_control": round(float(np.mean(observed > control)), 4)}
